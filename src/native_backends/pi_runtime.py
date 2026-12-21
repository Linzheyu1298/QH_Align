from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""Local-only PI model invocation and RAM-only native action-expert training.

Inputs are pre-normalized: state [B,32], RGB uint8 [B,224,224,3], prompt tokens, actions [B,H,32].
"""
from dataclasses import dataclass
from functools import lru_cache
import importlib
import inspect
import json
from pathlib import Path
import sys

REGISTRY = _assets / "casa"
CAMERAS = ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb')


def model_assets(registry=REGISTRY):
    if Path(registry) == REGISTRY:
        return {name+"_base": dict(
            model_root=str(_assets/"casa"/key), format="lerobot_pytorch_safetensors",
            weights_file=str(_assets/"casa"/key/"model.safetensors"), availability="completed",
            tokenizer_file=str(_assets/"tokenizers/paligemma_tokenizer.model"),
            source_root=str(_assets/"pi05/openpi"), action_horizon=50, action_dim=32,
            pi05=name=="pi05", max_token_len=length,
        ) for name,key,length in (("pi05","m01_casa",200),("pi0","m04_casa",96))}
    return json.loads(Path(registry).read_text())['models']


def asset(name, registry=REGISTRY):
    row = dict(model_assets(registry)[name])
    root = Path(row['model_root'])
    if row['availability'] not in ('existing_preserved', 'completed'):
        raise RuntimeError(f'{name} is not a complete local model')
    required = root/'params/_METADATA' if row['format']=='openpi_orbax' else root/'model.safetensors'
    if not required.is_file():
        raise FileNotFoundError(required)
    if row.get('weights_bytes') and required.stat().st_size != row['weights_bytes']:
        raise RuntimeError('local weight size differs from completed download')
    row['name'] = name
    return row


@dataclass
class PiBatch:
    images: dict
    image_masks: dict
    state: object
    tokens: object
    token_mask: object


def _map_lerobot_state_keys(original, expected):
    """Match published checkpoint names to the selected local policy layout.

    Keep exact keys first; Transformers versions differ on the ``vision_model`` wrapper.
    The caller checks for an exact final state dictionary.
    """
    mapped = {}
    for key, value in original.items():
        name = key if key.startswith('model.') else 'model.' + key
        candidates = (name,
            name.replace('.vision_tower.vision_model.', '.vision_tower.'),
            name.replace('.vision_tower.', '.vision_tower.vision_model.'))
        selected = next((candidate for candidate in candidates if candidate in expected), None)
        if selected is None:
            raise RuntimeError(f'unrecognized checkpoint parameter: {key}')
        if selected in mapped:
            raise RuntimeError(f'duplicate checkpoint parameter mapping: {selected}')
        mapped[selected] = value
    head = 'model.paligemma_with_expert.paligemma.lm_head.weight'
    embedding = 'model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight'
    if head in mapped and embedding in expected and embedding not in mapped:
        mapped[embedding] = mapped[head]
    return mapped


def _compatible_causal_mask(original):
    """Adapt API argument spellings without changing attention-mask semantics."""
    import functools
    parameters=inspect.signature(original).parameters
    @functools.wraps(original)
    def compatible(**kwargs):
        if 'inputs_embeds' not in parameters and 'input_embeds' in parameters:
            if 'inputs_embeds' in kwargs:kwargs['input_embeds']=kwargs.pop('inputs_embeds')
        if 'cache_position' not in parameters:kwargs.pop('cache_position',None)
        return original(**kwargs)
    return compatible


def _compatible_attention(original):
    """Ensure current PI calls really reuse the older attention API's KV cache."""
    import functools
    parameters=inspect.signature(original).parameters
    @functools.wraps(original)
    def compatible(*args,**kwargs):
        if 'past_key_values' not in parameters and 'past_key_value' in parameters:
            if 'past_key_values' in kwargs:kwargs['past_key_value']=kwargs.pop('past_key_values')
        return original(*args,**kwargs)
    return compatible


def _clone_legacy_cache(cache):
    """Clone older two-tensor DynamicCache layers without losing prefix tokens."""
    layers=tuple((keys.clone(),values.clone()) for keys,values in cache.to_legacy_cache())
    return type(cache).from_legacy_cache(layers)


def _compatible_pi_embedding_scale(backbone):
    """Restore Gemma v5's scaled embeddings when running LeRobot on v4.

    Current LeRobot delegates token scaling to GemmaTextScaledWordEmbedding.
    Transformers 4.53 uses plain nn.Embedding, while LeRobot's PiGemmaModel
    deliberately bypasses GemmaModel's old whole-input scaling. Apply the
    factor once to token embeddings (not image embeddings).
    """
    import torch
    if getattr(backbone,'_pi_legacy_token_scale_applied',False):
        return 'legacy_plain_embedding_token_sqrt_width_applied_once'
    embedding=backbone.paligemma.model.language_model.get_input_embeddings()
    if hasattr(embedding,'embed_scale'):
        return 'native_scaled_word_embedding'
    if type(embedding) is not torch.nn.Embedding:
        raise RuntimeError('unrecognized PI token embedding scaling semantics')
    original=backbone.embed_language_tokens
    def scaled(tokens):
        values=original(tokens)
        return values*(values.shape[-1]**.5)
    backbone.embed_language_tokens=scaled
    backbone._pi_legacy_token_scale_applied=True
    return 'legacy_plain_embedding_token_sqrt_width_applied_once'


def _expert_path(path, _value=None):
    parts = tuple(map(str, path))
    projections = ('action_in_proj','action_out_proj','state_proj',
        'action_time_mlp_in','action_time_mlp_out','time_mlp_in','time_mlp_out')
    return bool(parts) and (parts[0] in projections or
        (parts[:2]==('PaliGemma','llm') and any(p.endswith('_1') for p in parts[2:])))


@lru_cache(maxsize=8)
def _local_tokenizer(path):
    import sentencepiece
    return sentencepiece.SentencePieceProcessor(model_file=path)


def make_batch(row, images, state, prompts, *, token_state=None, tokenize_state=None,
               native_image_sizes=False):
    """Dataset-normalized state; already resized canonical RGB; local tokenizer.

    pi05 defaults to tokenizing the supplied 32D normalized state. For a
    dataset transform that tokenizes before padding (e.g. public DROID raw8),
    pass that exact normalized vector through token_state instead.
    tokenize_state=False preserves task recipes that omit discrete state
    tokens, such as pi05_libero. The default
    continues to follow the registered model family.

    native_image_sizes=True preserves source RGB dimensions for a runtime
    whose native policy performs float resizing. The usual 224x224 contract
    remains the default, including for all registered common variants.
    """
    import torch
    import sentencepiece
    if state.ndim!=2 or state.shape[1]!=32 or not state.is_floating_point():
        raise ValueError('supply dataset-normalized float state [B,32]')
    if not bool(torch.isfinite(state).all()):
        raise ValueError('nonfinite normalized state')
    size = state.shape[0]
    if len(prompts)!=size or not images or not set(images)<=set(CAMERAS):
        raise ValueError('one prompt per row and canonical camera names required')
    complete, masks = {}, {}
    for key, value in images.items():
        if native_image_sizes:
            valid_image=(value.ndim==4 and value.shape[0]==size and value.shape[-1]==3
                and value.shape[1]>0 and value.shape[2]>0)
        else:
            valid_image=value.shape==(size,224,224,3)
        if not valid_image or value.dtype!=torch.uint8:
            raise ValueError('supply uint8 RGB [B,H,W,3]' if native_image_sizes else
                'supply already resized uint8 RGB [B,224,224,3]')
        complete[key]=value.to(state.device)
        masks[key]=torch.ones(size,dtype=torch.bool,device=state.device)
    reference=next(iter(complete.values()))
    for key in CAMERAS:
        if key not in complete:
            complete[key]=torch.zeros_like(reference)
            masks[key]=torch.zeros(size,dtype=torch.bool,device=state.device)
    tokenizer=Path(row['tokenizer_file'])
    if not tokenizer.is_file():raise FileNotFoundError(tokenizer)
    codec=_local_tokenizer(str(tokenizer))
    # Token strings form a CPU boundary. Transfer the assembled batch once,
    # rather than issuing tiny GPU writes and one state readback per example.
    tokens=torch.zeros((size,row['max_token_len']),dtype=torch.int32)
    token_mask=torch.zeros_like(tokens,dtype=torch.bool)
    states=state if token_state is None else token_state
    include_state=row['pi05'] if tokenize_state is None else bool(tokenize_state)
    if include_state and (states.ndim!=2 or states.shape[0]!=size):
        raise ValueError('token_state must contain one normalized state per row')
    if include_state:
        bins=torch.linspace(-1,1,257,dtype=states.dtype,device=states.device)[:-1]
        quantized=(torch.bucketize(states.contiguous(),bins,right=True)-1).tolist()
    for i,prompt in enumerate(prompts):
        if not isinstance(prompt,str) or not prompt.strip():raise ValueError('empty task prompt')
        cleaned=prompt.strip().replace('_',' ').replace('\n',' ')
        if include_state:
            values=quantized[i]
            text=f"Task: {cleaned}, State: {' '.join(map(str,values))};\nAction: "
            encoded=codec.encode(text,add_bos=True)
        else:encoded=codec.encode(cleaned,add_bos=True)+codec.encode('\n')
        encoded=encoded[:row['max_token_len']]
        tokens[i,:len(encoded)]=torch.tensor(encoded,dtype=torch.int32)
        token_mask[i,:len(encoded)]=True
    return PiBatch(complete,masks,state,tokens.to(state.device),token_mask.to(state.device))


def _validate_targets(row,batch,actions,valid):
    import torch
    shape=(batch.state.shape[0],row['action_horizon'],32)
    if tuple(actions.shape)!=shape or not bool(torch.isfinite(actions).all()):
        raise ValueError(f'normalized finite targets must have shape {shape}')
    if valid is None:valid=torch.ones(shape[:2],dtype=torch.bool,device=actions.device)
    if tuple(valid.shape)!=shape[:2] or not bool(valid.any()):
        raise ValueError('nonempty valid-length mask [B,H] required')
    if valid.dtype!=torch.bool:raise ValueError('valid-length mask must be boolean')
    return valid


class LeRobotPiRuntime:
    def __init__(self,row,device='cuda:0'):
        import torch
        from safetensors.torch import load_file
        sys.path.insert(0,str(Path(row['source_root'])/'src'))
        # Import only the PI subpackage to avoid eager optional backend imports in LeRobot.
        import types
        if 'lerobot.policies' not in sys.modules:
            import lerobot
            policies=types.ModuleType('lerobot.policies')
            policies.__path__=[str(Path(row['source_root'])/'src/lerobot/policies')]
            sys.modules['lerobot.policies']=policies
            lerobot.policies=policies
        family='pi05' if row['pi05'] else 'pi0'
        config_module=importlib.import_module(f'lerobot.policies.{family}.configuration_{family}')
        policy_module=importlib.import_module(f'lerobot.policies.{family}.modeling_{family}')
        prefix='PI05' if row['pi05'] else 'PI0'
        cfg=getattr(config_module,prefix+'Config').from_pretrained(row['model_root'])
        cfg.device=device;cfg.dtype='bfloat16';cfg.compile_model=False
        cfg.gradient_checkpointing=True
        cfg.train_expert_only=True
        # Skip random initialization; all parameters are loaded below.
        from transformers.modeling_utils import no_init_weights
        with no_init_weights():
            policy=getattr(policy_module,prefix+'Policy')(cfg)
        # API-only compatibility for the selected local Transformers version.
        pg=importlib.import_module('lerobot.policies.pi_gemma')
        pg.create_causal_mask=_compatible_causal_mask(pg.create_causal_mask)
        if callable(getattr(pg.DynamicCache,'from_legacy_cache',None)):
            policy_module.clone_past_key_values=_clone_legacy_cache
        original=load_file(row['weights_file'],device='cpu')
        mapped=_map_lerobot_state_keys(original,set(policy.state_dict()))
        missing,unexpected=policy.load_state_dict(mapped,strict=False)
        if missing or unexpected:
            raise RuntimeError(f'nonexact checkpoint mapping: missing={missing[:5]}, unexpected={unexpected[:5]}')
        del mapped,original
        self.asset=row;self.device=torch.device(device);self.policy=policy.to(self.device)
        self.model=self.policy.model
        self.model.requires_grad_(False)
        backbone=self.model.paligemma_with_expert
        # Transformers 4.53 returns projected image tokens directly; adapt to pooler_output.
        image_model=backbone.paligemma.model
        image_features=image_model.get_image_features
        def compatible_image_features(*args,**kwargs):
            result=image_features(*args,**kwargs)
            return types.SimpleNamespace(pooler_output=result) if isinstance(result,torch.Tensor) else result
        image_model.get_image_features=compatible_image_features
        self.token_embedding_compatibility=_compatible_pi_embedding_scale(backbone)
        for language_model in (image_model.language_model,backbone.gemma_expert.model):
            for layer in language_model.layers:
                layer.self_attn.forward=_compatible_attention(layer.self_attn.forward)
        modules=[backbone.gemma_expert.model]
        for name in ('action_in_proj','action_out_proj','state_proj',
                     'action_time_mlp_in','action_time_mlp_out','time_mlp_in','time_mlp_out'):
            if hasattr(self.model,name):modules.append(getattr(self.model,name))
        for module in modules:module.float().requires_grad_(True)
        self.parameters=[p for p in self.model.parameters() if p.requires_grad]
        if not self.parameters or any(p.requires_grad for p in backbone.paligemma.parameters()):
            raise RuntimeError('action-expert training boundary invalid')
        if any(p.requires_grad for p in backbone.gemma_expert.lm_head.parameters()):
            raise RuntimeError('unused expert language head must remain frozen')
        self.optimizer=None

    def prepare_normalized(self,*args,**kwargs):return make_batch(self.asset,*args,**kwargs)

    def prepare_native_normalized(self,*args,**kwargs):
        """Preserve source pixels until this policy's native float resize."""
        return make_batch(self.asset,*args,native_image_sizes=True,**kwargs)

    def _batch(self,batch):
        import torch
        result={'observation.state':batch.state.to(self.device),
            'observation.language.tokens':batch.tokens.to(self.device,dtype=torch.long),
            'observation.language.attention_mask':batch.token_mask.to(self.device)}
        for key,image in batch.images.items():
            mask=batch.image_masks[key]
            if bool(mask.all()):
                mapping=self.asset.get('camera_feature_map',{})
                feature=mapping.get(key,'observation.images.'+key)
                if not feature.startswith('observation.images.') or feature in result:
                    raise ValueError('invalid or duplicate registered camera feature')
                result[feature]=image.to(self.device,dtype=torch.float32).div(255).permute(0,3,1,2)
            elif bool(mask.any()):raise ValueError('LeRobot requires homogeneous camera availability in each batch')
        return result

    def predict(self,batch,*,seed=0,noise=None):
        import torch
        self.policy.eval()
        with torch.random.fork_rng(devices=[self.device.index or 0]),torch.inference_mode(),\
                torch.autocast('cuda',dtype=torch.bfloat16):
            torch.manual_seed(seed)
            kwargs={} if noise is None else {'noise':noise.to(self.device)}
            return self.policy.predict_action_chunk(self._batch(batch),**kwargs)

    def _loss(self,batch,actions,valid,seed):
        import torch
        valid=_validate_targets(self.asset,batch,actions,valid).to(self.device)
        values=self._batch(batch)
        images,masks=self.policy._preprocess_images(values)
        tokens=values['observation.language.tokens'];token_mask=values['observation.language.attention_mask']
        actions=actions.to(self.device)
        with torch.random.fork_rng(devices=[self.device.index or 0]),\
                torch.autocast('cuda',dtype=torch.bfloat16):
            torch.manual_seed(seed)
            noise=self.model.sample_noise(actions.shape,actions.device)
            times=self.model.sample_time(actions.shape[0],actions.device)
            if self.asset['pi05']:
                losses=self.model.forward(images,masks,tokens,token_mask,actions,noise,times)
            else:
                losses=self.model.forward(images,masks,tokens,token_mask,
                    values['observation.state'],actions,noise,times)
        return (losses.mean(dim=-1)*valid).sum()/valid.sum()

    def loss(self,batch,actions,*,valid=None,seed=0):
        self.policy.train()
        self.model.paligemma_with_expert.paligemma.eval()
        return self._loss(batch,actions,valid,seed)

    def train_step(self,batch,actions,*,valid=None,seed=0,lr=1e-4,weight_decay=.01):
        import torch
        if self.optimizer is None:
            self.optimizer=torch.optim.AdamW(self.parameters,lr=lr,weight_decay=weight_decay)
        self.optimizer.zero_grad(set_to_none=True)
        loss=self.loss(batch,actions,valid=valid,seed=seed)
        if not bool(torch.isfinite(loss)):raise RuntimeError('nonfinite native flow loss')
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(self.parameters,1.)
        if not bool(torch.isfinite(norm)) or float(norm)<=0:raise RuntimeError('invalid native expert gradient')
        self.optimizer.step()
        return {'loss':float(loss.detach()),'gradient_global_norm':float(norm),'checkpoint_written':False}


class OpenPiRuntime:
    def __init__(self,row,device='cuda:0'):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        sys.path.insert(0,str(Path(row['source_root'])/'src'))
        existing=sys.modules.get('openpi')
        if existing is not None and existing.__file__ and not Path(existing.__file__).resolve().is_relative_to(Path(row['source_root'])):
            raise RuntimeError('different OpenPI source already loaded; use a separate process for this model')
        from openpi.models import model as model_lib
        from openpi.models.pi0_config import Pi0Config
        if jax.default_backend()!='gpu' or len(jax.devices())!=1:
            raise RuntimeError('isolate exactly one CUDA device before importing JAX')
        if device!='cuda:0':raise ValueError('use cuda:0 inside the isolated visible GPU')
        cfg=Pi0Config(pi05=row['pi05'],action_horizon=row['action_horizon'],
            action_dim=32,max_token_len=row['max_token_len'])
        model=cfg.load(model_lib.restore_params(row['params_root'],dtype=jnp.float32))
        self.asset=row;self.config=cfg;self.filter=nnx.All(nnx.Param,_expert_path)
        self.graph,self.selected,self.frozen=nnx.split(model,self.filter,...)
        self.selected=jax.tree.map(lambda x:x.astype(jnp.float32),self.selected)
        self.frozen=jax.tree.map(lambda x:x.astype(jnp.bfloat16)
            if hasattr(x,'dtype') and jnp.issubdtype(x.dtype,jnp.floating) else x,self.frozen)
        if not self.selected.flat_state():raise RuntimeError('empty native expert boundary')
        self.optimizer=None
        def predict(selected,constant,observation,key):
            m=nnx.merge(self.graph,selected,constant);m.eval()
            return m.sample_actions(key,observation,num_steps=10)
        self._predict=jax.jit(predict)
        self._gradient=jax.jit(jax.value_and_grad(self._objective,argnums=0))

    def prepare_normalized(self,*args,**kwargs):return make_batch(self.asset,*args,**kwargs)

    def _observation(self,batch):
        import jax
        import jax.numpy as jnp
        from openpi.models.model import Observation
        to_jax=lambda x:jax.dlpack.from_dlpack(x.to('cuda:0').contiguous())
        return Observation(images={k:to_jax(v).astype(jnp.float32)/255*2-1 for k,v in batch.images.items()},
            image_masks={k:to_jax(v) for k,v in batch.image_masks.items()},
            state=to_jax(batch.state),tokenized_prompt=to_jax(batch.tokens),
            tokenized_prompt_mask=to_jax(batch.token_mask))

    def predict(self,batch,*,seed=0):
        import jax
        return jax.block_until_ready(self._predict(self.selected,self.frozen,
            self._observation(batch),jax.random.key(seed)))

    def _objective(self,selected,constant,observation,actions,valid,key):
        import jax.numpy as jnp
        from flax import nnx
        model=nnx.merge(self.graph,selected,constant)
        losses=model.compute_loss(key,observation,actions,train=True)
        return jnp.sum(losses*valid)/jnp.maximum(jnp.sum(valid),1.)

    def _inputs(self,batch,actions,valid):
        import jax
        valid=_validate_targets(self.asset,batch,actions,valid)
        return self._observation(batch),jax.dlpack.from_dlpack(actions.to('cuda:0').contiguous()),\
            jax.dlpack.from_dlpack(valid.to('cuda:0').contiguous())

    def loss(self,batch,actions,*,valid=None,seed=0):
        import jax
        return self._objective(self.selected,self.frozen,*self._inputs(batch,actions,valid),jax.random.key(seed))

    def train_step(self,batch,actions,*,valid=None,seed=0,lr=1e-4,weight_decay=.01):
        import jax
        import optax
        if self.optimizer is None:
            self.tx=optax.chain(optax.clip_by_global_norm(1.),optax.adamw(lr,weight_decay=weight_decay))
            self.optimizer=self.tx.init(self.selected)
        args=self._inputs(batch,actions,valid)
        value,grads=self._gradient(self.selected,self.frozen,*args,jax.random.key(seed))
        norm=optax.global_norm(grads)
        import math
        if not math.isfinite(float(value)) or not math.isfinite(float(norm)) or float(norm)<=0:
            raise RuntimeError('invalid native flow loss/gradient')
        updates,self.optimizer=self.tx.update(grads,self.optimizer,self.selected)
        self.selected=optax.apply_updates(self.selected,updates)
        return {'loss':float(value),'gradient_global_norm':float(norm),'checkpoint_written':False}


def load_pi(name,*,device='cuda:0',registry=REGISTRY,backend=None,action_horizon=None):
    """Model-name-only entry; select its actual local format, no network access."""
    row=asset(name,registry)
    if backend == 'fast_droid_openpi':
        from .pi_fast_droid_runtime import FastDroidRuntime
        return FastDroidRuntime(row,device)
    if backend == 'public_orbax_torch':
        from .pi_public_runtime import PublicOrbaxTorchRuntime
        return PublicOrbaxTorchRuntime(row,device)
    if backend == 'robodojo_orbax_torch':
        from .pi_robodojo_runtime import RoboDojoOrbaxTorchRuntime
        return RoboDojoOrbaxTorchRuntime(row,device)
    if backend == 'specialized_native_openpi':
        from .pi_specialized_runtime import SpecializedPiRuntime
        return SpecializedPiRuntime(row,device)
    if backend == 'kinrt_native_r0':
        from .pi_kinrt_runtime import KinRTNativeR0Runtime
        return KinRTNativeR0Runtime(row,device)
    if backend == 'rc365_fast_openpi':
        from .rc365_fast_runtime import FastOpenPiRuntime
        return FastOpenPiRuntime(row,device)
    if backend is not None:
        raise ValueError(f'unknown pi backend: {backend}')
    cls=OpenPiRuntime if row['format']=='openpi_orbax' else LeRobotPiRuntime
    return cls(row,device)
