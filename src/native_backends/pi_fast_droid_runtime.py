"""Frozen-prefix Torch expert training over shared Orbax DROID weights.

Native Augmax/flow randomness use a bounded JAX CUDA pool. Model arithmetic,
gradients, optimizer state and distributed synchronization all use Torch.
"""
from __future__ import annotations
from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo

import gc
import os
from dataclasses import replace
from pathlib import Path
import sys
import types

import torch

from .pi_runtime import make_batch, _validate_targets

FAST_SOURCE = Path(os.environ.get('FR3_PI_FAST_SOURCE',str(_assets/'pi05/openpi'))).resolve()
FAST_PYTHON = Path(sys.executable)
BACKEND = 'fast_droid_openpi'


def dlpack_contiguous_copy(value):
    """Fresh storage keeps small bool-mask slices aligned for JAX CUDA kernels."""
    return value.contiguous().clone()


class FastDroidRuntime:
    backend_name = BACKEND

    def validate_asset(self, row):
        if row['name'] not in ('pi0_droid','pi05_droid') or row['format'] != 'openpi_orbax':
            raise ValueError('fast-DROID requires the shared native DROID checkpoint')

    def load_parameters(self, row, model, device):
        import jax
        import jax.numpy as jnp
        from openpi.models import model as model_lib
        from .pi_fast_droid_mapping import map_orbax_params, strict_model_mapping
        sharding = jax.sharding.SingleDeviceSharding(jax.devices('cpu')[0])
        params = model_lib.restore_params(row['params_root'],dtype=jnp.float32,sharding=sharding)
        mapped, consumed = map_orbax_params(params, device=device, pi05=row['pi05'])
        mapped = strict_model_mapping(mapped, model.state_dict())
        model.load_state_dict(mapped, strict=True, assign=True)
        return dict(source_leaves=len(consumed), torch_entries=len(mapped),
            all_source_leaves_consumed=True, strict_torch_load=True)

    def __init__(self, row, device='cuda:0'):
        self.validate_asset(row)
        existing = sys.modules.get('openpi')
        if existing is not None and existing.__file__ and not Path(existing.__file__).resolve().is_relative_to(FAST_SOURCE):
            raise RuntimeError('use a separate process for the fast OpenPI source')
        sys.path.insert(0, str(FAST_SOURCE/'src'))
        import jax
        import jax.numpy as jnp
        from openpi.models import model as model_lib
        from openpi.models.pi0_config import Pi0Config
        from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
        from .pi_fast_droid_mapping import map_orbax_params, strict_model_mapping
        self.asset, self.device, self.backend = row, torch.device(device), self.backend_name
        self.config = Pi0Config(pi05=row['pi05'],action_horizon=row['action_horizon'],
            action_dim=32,max_token_len=row['max_token_len'],pytorch_compile_mode=None,
            combined_gradient_checkpointing=False)
        with torch.device('meta'):
            model = PI0Pytorch(self.config)
        model.paligemma_with_expert.gemma_expert.lm_head = torch.nn.Identity()
        self.mapping_receipt = self.load_parameters(row, model, self.device)
        # HF excludes deterministic rotary/position buffers from state_dict.
        # Materialize them from their defining config after meta construction.
        buffers=[]
        for name,module in model.named_modules():
            if hasattr(module,'rope_init_fn'):
                frequency,scaling=module.rope_init_fn(module.config,self.device)
                module.inv_freq=frequency
                module.original_inv_freq=frequency
                module.attention_scaling=scaling
                buffers.append(name+'.inv_freq')
            if 'position_ids' in module._buffers and module.position_ids.is_meta:
                module.position_ids=torch.arange(module.position_ids.shape[-1],device=self.device).expand_as(module.position_ids)
                buffers.append(name+'.position_ids')
        if any(v.is_meta for v in model.parameters()) or any(v.is_meta for v in model.buffers()):
            raise RuntimeError('unmaterialized model tensor after strict Orbax loading')
        self.mapping_receipt.update(
            unused_expert_language_head_removed=True, weights_copied_to_disk=False,
            deterministic_nonpersistent_buffers=buffers)
        model.requires_grad_(False)
        modules = [model.paligemma_with_expert.gemma_expert.model]
        for name in ('action_in_proj','action_out_proj','state_proj','action_time_mlp_in',
                     'action_time_mlp_out','time_mlp_in','time_mlp_out'):
            if hasattr(model,name):
                modules.append(getattr(model,name))
        for module in modules:
            module.float().requires_grad_(True)
        def projection_forward(layer, value):
            with torch.autocast('cuda', enabled=False):
                return torch.nn.functional.linear(value.float(),layer.weight,layer.bias)
        for name in ('action_in_proj','action_out_proj','state_proj','action_time_mlp_in',
                     'action_time_mlp_out','time_mlp_in','time_mlp_out'):
            if hasattr(model,name):
                getattr(model,name).forward = types.MethodType(projection_forward,getattr(model,name))
        suffix = model.embed_suffix
        def suffix_bfloat16(*args,**kwargs):
            embeds,padding,attention,condition = suffix(*args,**kwargs)
            return embeds.to(torch.bfloat16),padding,attention,condition
        model.embed_suffix = suffix_bfloat16
        image_model = model.paligemma_with_expert.paligemma.model
        image_features = image_model.get_image_features
        def image_tensor(*args,**kwargs):
            output = image_features(*args,**kwargs)
            return output.pooler_output if hasattr(output,'pooler_output') else output
        image_model.get_image_features = image_tensor
        model.gradient_checkpointing_disable()
        self.model = model
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.parameter_names = [name for name,p in model.named_parameters() if p.requires_grad]
        self.optimizer = None
        self._initial = None
        if not self.parameters or any(p.requires_grad for p in model.paligemma_with_expert.paligemma.parameters()):
            raise RuntimeError('invalid expert/frozen boundary')
        gc.collect()

    def prepare_normalized(self,*args,**kwargs):
        return make_batch(self.asset,*args,**kwargs)

    def observation(self, batch):
        from openpi.models.model import Observation
        return Observation(images={k:v.to(self.device).permute(0,3,1,2).float()/255*2-1
            for k,v in batch.images.items()},image_masks=batch.image_masks,
            state=batch.state,tokenized_prompt=batch.tokens.long(),tokenized_prompt_mask=batch.token_mask)

    def random_inputs(self,batch,actions,*,seed,rank=0,train=True):
        """Same native preprocessing/distributions; independent rank streams."""
        import jax
        from openpi.models import model as model_lib
        from openpi.models.model import Observation
        if not hasattr(self,'_random_inputs'):
            roles=getattr(self,'camera_augmentation_roles',{})
            aliases={key:(key.replace('wrist','base') if roles.get(key)=='third_person' else key)
                     for key in ('base_0_rgb','left_wrist_0_rgb','right_wrist_0_rgb')}
            def random_inputs(obs,target,key,train):
                aug,noise,time = jax.random.split(key,3)
                obs=replace(obs,images={aliases[k]:v for k,v in obs.images.items()},
                            image_masks={aliases[k]:v for k,v in obs.image_masks.items()})
                obs = model_lib.preprocess_observation(aug,obs,train=train,image_keys=tuple(aliases.values()))
                obs=replace(obs,images={k:obs.images[v] for k,v in aliases.items()},
                            image_masks={k:obs.image_masks[v] for k,v in aliases.items()})
                return obs,jax.random.normal(noise,target.shape),\
                    jax.random.beta(time,1.5,1,target.shape[:-2])*.999+.001
            self._random_inputs = jax.jit(random_inputs,static_argnums=(3,))
        to_jax = lambda x: jax.dlpack.from_dlpack(dlpack_contiguous_copy(x))
        obs = Observation(images={k:to_jax(v.float()/255*2-1) for k,v in batch.images.items()},
            image_masks={k:to_jax(v) for k,v in batch.image_masks.items()},state=to_jax(batch.state),
            tokenized_prompt=to_jax(batch.tokens),tokenized_prompt_mask=to_jax(batch.token_mask))
        key = jax.random.fold_in(jax.random.key(seed),rank)
        obs,noise,time = self._random_inputs(obs,to_jax(actions),key,train)
        tensor = torch.from_dlpack
        result = Observation(images={k:tensor(v).permute(0,3,1,2).contiguous() for k,v in obs.images.items()},
            image_masks={k:tensor(v) for k,v in obs.image_masks.items()},state=tensor(obs.state),
            tokenized_prompt=tensor(obs.tokenized_prompt).long(),
            tokenized_prompt_mask=tensor(obs.tokenized_prompt_mask))
        return result,tensor(noise),tensor(time)

    def prepare_prefix(self, observation):
        self.model.paligemma_with_expert.paligemma.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.prepare_prefix_cache(observation,train=False)

    def losses(self,prefix,actions,noise,time):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.forward_from_prefix_cache(prefix,actions,noise=noise,time=time)

    def loss(self,batch,actions,*,valid=None,seed=0,rank=0,train=False):
        valid = _validate_targets(self.asset,batch,actions,valid)
        obs,noise,time = self.random_inputs(batch,actions,seed=seed,rank=rank,train=train)
        losses = self.losses(self.prepare_prefix(obs),actions,noise,time).mean(-1)
        return (losses*valid).sum()/valid.sum()

    def predict(self,batch,*,seed=0,noise=None):
        generator = torch.Generator(device=self.device).manual_seed(seed)
        if noise is None:
            noise = torch.randn((len(batch.state),self.asset['action_horizon'],32),
                device=self.device,generator=generator)
        self.model.eval()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            return self.model.sample_actions(self.device,self.observation(batch),noise=noise,num_steps=10).float()

    def capture_initial(self):
        self._initial = {name:p.detach().cpu().clone() for name,p in self.model.named_parameters() if p.requires_grad}

    def reset_initial(self):
        if self._initial is None:
            raise RuntimeError('initial expert not retained in RAM')
        self.optimizer = None
        with torch.no_grad():
            for name,p in self.model.named_parameters():
                if p.requires_grad:
                    p.copy_(self._initial[name])
                    p.grad = None

    def replica_bias_difference(self):
        import torch.distributed as dist
        bias = self.model.action_out_proj.bias.detach()
        copies = [torch.empty_like(bias) for _ in range(dist.get_world_size())]
        dist.all_gather(copies,bias)
        return float((torch.stack(copies)-copies[0]).abs().max())
