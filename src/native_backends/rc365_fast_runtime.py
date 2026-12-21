"""Adapter for local OpenPI using JAX-supplied training augmentation and flow noise."""
from __future__ import annotations

import gc
from pathlib import Path
import sys
import time

from . import rc365_stage as c


def map_base_keys(source, expected):
    mapped, mapping = {}, []
    for key, value in source.items():
        stripped = key.removeprefix('model.')
        candidates = [stripped,
            stripped.replace('.vision_tower.vision_model.', '.vision_tower.'),
            stripped.replace('.vision_tower.', '.vision_tower.vision_model.'),
            stripped.replace('.paligemma.model.language_model.', '.paligemma.language_model.'),
            stripped.replace('.paligemma.language_model.', '.paligemma.model.language_model.')]
        target = next((k for k in candidates if k in expected), None)
        if target is None or target in mapped:
            raise RuntimeError(f'non-exact base parameter mapping: {key}')
        if tuple(value.shape) != tuple(expected[target].shape):
            raise RuntimeError(f'parameter shape differs: {key} -> {target}')
        mapped[target] = value
        mapping.append(dict(source=key, target=target, shape=list(value.shape)))
    # The published safetensors omits the tied PaliGemma token embedding.
    head = 'paligemma_with_expert.paligemma.lm_head.weight'
    for target in expected:
        if target not in mapped and target.endswith('language_model.embed_tokens.weight') and head in mapped:
            mapped[target] = mapped[head]
            mapping.append(dict(source=head, target=target, tied_embedding=True,
                                shape=list(mapped[head].shape)))
    missing = sorted(set(expected)-set(mapped))
    if missing:
        raise RuntimeError(f'unloaded fast OpenPI parameters: {missing[:20]}')
    return mapped, mapping


class FastOpenPiRuntime:
    def __init__(self, row, device='cuda:0'):
        import torch
        from safetensors.torch import load_file
        from transformers.modeling_utils import no_init_weights
        sys.path.insert(0, str(c.FAST/'src'))
        from openpi.models.pi0_config import Pi0Config
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
        actual = Path(sys.modules[PI0Pytorch.__module__].__file__).resolve()
        if not actual.is_relative_to(c.FAST.resolve()):
            raise RuntimeError(f'wrong fast OpenPI module: {actual}')
        orbax=row['format']=='openpi_orbax' and row['name'] in ('pi0_robocasa_human300','pi05_robocasa_human300')
        if row['format'] != 'lerobot_pytorch_safetensors' and not orbax:
            raise RuntimeError('this adapter admits the existing generic bases and the two fixed RoboCasa Human300 endpoints')
        self.asset, self.device = row, torch.device(device)
        began = time.monotonic()
        self.config = Pi0Config(pi05=row['pi05'], max_token_len=200 if row['pi05'] else 96,
                                action_horizon=50, action_dim=32,
                                pytorch_compile_mode=None, combined_gradient_checkpointing=False)
        with torch.device('meta' if orbax else 'cpu'),no_init_weights():
            model = PI0Pytorch(self.config)
        if orbax:
            import os
            os.environ['JAX_PLATFORMS']='cpu'
            import jax
            from openpi.models import model as model_lib
            from .pi_fast_droid_mapping import map_orbax_params,strict_model_mapping
            from .pi_public_runtime import native_orbax_metadata_paths
            model.paligemma_with_expert.gemma_expert.lm_head=torch.nn.Identity()
            with native_orbax_metadata_paths(row['params_root']):
                # Use CPU JAX to deserialize checkpoint arrays with on-disk dtypes; casts run on CUDA.
                params=model_lib.restore_params(row['params_root'],dtype=None,sharding=jax.sharding.SingleDeviceSharding(jax.devices('cpu')[0]))
            mapped,consumed=map_orbax_params(params,device=self.device,pi05=row['pi05'])
            mapped=strict_model_mapping(mapped,model.state_dict());model.load_state_dict(mapped,strict=True,assign=True)
            self.parameter_mapping=dict(source_leaves=consumed,torch_entries=len(mapped),all_source_leaves_consumed=True,
                strict_torch_load=True,checkpoint_file_bridge='Orbax JAX CPU, original stored dtype',layout_cast_device=str(self.device),weights_copied_to_disk=False)
            del params,mapped
            for _,module in model.named_modules():
                if hasattr(module,'rope_init_fn'):
                    frequency,scaling=module.rope_init_fn(module.config,self.device)
                    module.inv_freq=frequency;module.original_inv_freq=frequency;module.attention_scaling=scaling
                if 'position_ids' in module._buffers and module.position_ids.is_meta:
                    module.position_ids=torch.arange(module.position_ids.shape[-1],device=self.device).expand_as(module.position_ids)
            if any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers()):raise RuntimeError('RoboCasa endpoint has an unmaterialized native tensor')
        else:
            original = load_file(row['weights_file'], device='cpu')
            mapped, self.parameter_mapping = map_base_keys(original, model.state_dict())
            model.load_state_dict(mapped, strict=True, assign=True)
            del original, mapped
        model.requires_grad_(False)
        # Freeze the visual/language trunk; keep expert, state, time, and action projections in FP32.
        model.paligemma_with_expert.paligemma.to(torch.bfloat16)
        modules = [model.paligemma_with_expert.gemma_expert.model]
        for name in ('action_in_proj','action_out_proj','state_proj',
                     'action_time_mlp_in','action_time_mlp_out','time_mlp_in','time_mlp_out'):
            if hasattr(model,name):
                modules.append(getattr(model,name))
        for module in modules:
            module.float().requires_grad_(True)
        # Keep outer nnx projections in FP32 outside transformer autocast.
        import types
        def projection_forward(layer, value):
            with torch.autocast('cuda',enabled=False):
                return torch.nn.functional.linear(value.float(),layer.weight,layer.bias)
        for name in ('action_in_proj','action_out_proj','state_proj',
                     'action_time_mlp_in','action_time_mlp_out','time_mlp_in','time_mlp_out'):
            if hasattr(model,name):
                getattr(model,name).forward=types.MethodType(projection_forward,getattr(model,name))
        original_suffix=model.embed_suffix
        def suffix_bfloat16(*args,**kwargs):
            embeddings,padding,attention,condition=original_suffix(*args,**kwargs)
            return embeddings.to(torch.bfloat16),padding,attention,condition
        model.embed_suffix=suffix_bfloat16
        self.model = model.to(self.device)
        self.model.gradient_checkpointing_disable()
        # Match expected pooler_output container.
        image_model = self.model.paligemma_with_expert.paligemma.model
        original_image = image_model.get_image_features
        def image_tensor(*args, **kwargs):
            output = original_image(*args, **kwargs)
            return output.pooler_output if hasattr(output,'pooler_output') else output
        image_model.get_image_features = image_tensor
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.parameter_names = [k for k,p in model.named_parameters() if p.requires_grad]
        if not self.parameters or any(p.requires_grad for p in model.paligemma_with_expert.paligemma.parameters()):
            raise RuntimeError('invalid full-expert boundary')
        if any(p.requires_grad for p in model.paligemma_with_expert.gemma_expert.lm_head.parameters()):
            raise RuntimeError('unused language head trainable')
        self.initial = {k:p.detach().cpu().clone() for k,p in model.named_parameters() if p.requires_grad}
        self.optimizer = None
        self.load_seconds = time.monotonic()-began
        self.backend_source = str(actual)
        gc.collect()

    def restore_initial(self):
        import torch
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            self.optimizer = None
        with torch.no_grad():
            for k,p in self.model.named_parameters():
                if p.requires_grad:
                    p.copy_(self.initial[k])
                    p.grad = None
    def reset(self):
        import torch
        self.restore_initial()
        self.optimizer = torch.optim.AdamW(self.parameters, lr=1e-4, betas=(0.9,0.999),
                                           eps=1e-8, weight_decay=.01, foreach=True)
        return self.optimizer

    def release_fit(self):
        self.optimizer = None
        for p in self.parameters:
            p.grad = None

    def observation(self, observation):
        """Same-device JAX to Torch interop, no expert action input."""
        import torch
        from openpi.models.model import Observation
        def tensor(x):
            return torch.from_dlpack(x).to(self.device)
        return Observation(images={k:tensor(v).permute(0,3,1,2).contiguous() for k,v in observation.images.items()},
            image_masks={k:tensor(v) for k,v in observation.image_masks.items()},
            state=tensor(observation.state), tokenized_prompt=tensor(observation.tokenized_prompt).long(),
            tokenized_prompt_mask=tensor(observation.tokenized_prompt_mask))

    def prepare_prefix(self, observation):
        # Disable PyTorch augmentation because JAX augmentation has already run.
        import torch
        self.model.paligemma_with_expert.paligemma.eval()
        with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.prepare_prefix_cache(observation, train=False)

    def losses(self, prefix, actions, noise, time):
        import torch
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.forward_from_prefix_cache(prefix, actions, noise=noise, time=time)

    def predict(self, observation, noise, *, features=False):
        import torch
        self.model.eval()
        first = sum3 = sumk = None
        calls = []
        def hook(_module, _args, output):
            nonlocal first, sum3, sumk
            value = output[0] if isinstance(output,tuple) else output
            value = value[:,-50:].detach().float()
            index = len(calls)
            calls.append(index)
            if index==0:
                first=value.clone(); sum3=torch.zeros_like(value); sumk=torch.zeros_like(value)
            if index in (0,4,9): sum3.add_(value)
            sumk.add_(value)
        handle = self.model.paligemma_with_expert.gemma_expert.model.norm.register_forward_hook(hook) if features else None
        try:
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                result = self.model.sample_actions(self.device, observation, noise=noise, num_steps=10)
        finally:
            if handle is not None: handle.remove()
        descriptor = None
        if features:
            if len(calls)!=10: raise RuntimeError(f'expected ten final norm action calls: {len(calls)}')
            pooled=torch.stack([first,sum3/3,sumk/10])
            descriptor=torch.cat([pooled.mean(2),pooled.std(2,unbiased=False)],-1)
        return result.float(),descriptor

    def training_randomness(self, observation, actions, *, seed, update, micro):
        """Exactly the prior key splitting, Augmax and flow variable sampling."""
        import jax
        import torch
        from openpi.models import model as model_lib
        if not hasattr(self,'_randomness'):
            def random_inputs(obs, target, key):
                preprocessing_key, noise_key, time_key = jax.random.split(key,3)
                augmented = model_lib.preprocess_observation(preprocessing_key, obs, train=True)
                noise = jax.random.normal(noise_key, target.shape)
                time = jax.random.beta(time_key,1.5,1,target.shape[:-2])*.999+.001
                return augmented,noise,time
            self._randomness = jax.jit(random_inputs)
        update_key=jax.random.fold_in(jax.random.key(seed),update)
        key=jax.random.split(update_key,4)[micro]
        obs, noise, time=self._randomness(observation,actions,key)
        return self.observation(obs),torch.from_dlpack(noise),torch.from_dlpack(time)
