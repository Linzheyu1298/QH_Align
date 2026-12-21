"""Pinned SF/KinRT native JAX graphs behind the common PI loading entry."""
from __future__ import annotations
import dataclasses
import sys
import types
from pathlib import Path
import torch


class SpecializedPiRuntime:
    def __init__(self,row,device='cuda:0'):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from flax.traverse_util import flatten_dict,unflatten_dict
        assert device=='cuda:0' and jax.default_backend()=='gpu' and len(jax.devices())==1
        sys.path.insert(0,str(Path(row['source_root'])/'src'))
        from openpi.models import model as native_model
        from openpi.models.pi0_config import Pi0Config
        self.asset=row;self.optimizer=None;self.model_id=row['model_id']
        if self.model_id!=14:raise NotImplementedError('KinRT official loader/router mapping is admitted separately')
        from openpi.models.pi0_align import Pi0Align
        def sf_config(lora=False):
            model=Pi0Config(pi05=True,paligemma_variant='gemma_2b_lora' if lora else 'gemma_2b',
                action_expert_variant='gemma_300m_lora' if lora else 'gemma_300m')
            return types.SimpleNamespace(model=model,vla_layers_align=12,vggt_dim=1024,
                vla_adapt_layers_align=False,vggt_adapt_layers_align=False,
                iSF_zscore=False,use_vlm_norm=True,align_loss_coeff=.2)
        self.config=sf_config(True)
        original=native_model.restore_params(row['params_root'],dtype=jnp.bfloat16)
        original_flat=flatten_dict(original)
        if row['origin']=='base':
            # Preserve constructor RNG traversal; XLA removes unused backbone initializers.
            @jax.jit
            def projector_initialization():
                full=Pi0Align(sf_config(False),nnx.Rngs(2026))
                _,full_state=nnx.split(full)
                return full_state.to_pure_dict()['align_projector']
            initialized=jax.block_until_ready(projector_initialization())
            for path,value in flatten_dict(initialized).items():
                original_flat[('align_projector',)+path]=value
        baseline=nnx.eval_shape(lambda:Pi0Align(sf_config(False),nnx.Rngs(2026)))
        baseline_graph,baseline_state=nnx.split(baseline)
        expected=flatten_dict(baseline_state.to_pure_dict())
        assert set(expected)==set(original_flat),(sorted(set(expected)-set(original_flat)),sorted(set(original_flat)-set(expected)))
        assert all(expected[p].shape==v.shape for p,v in original_flat.items())
        baseline_state.replace_by_pure_dict(unflatten_dict(original_flat))
        self.baseline_graph=baseline_graph;self.baseline_state=baseline_state
        abstract=nnx.eval_shape(lambda:Pi0Align(self.config,nnx.Rngs(2026)))
        graph,state=nnx.split(abstract);desired=flatten_dict(state.to_pure_dict())
        added=[]
        for ordinal,(path,spec) in enumerate(sorted(desired.items())):
            if path in original_flat:
                assert spec.shape==original_flat[path].shape
                desired[path]=original_flat[path]
            else:
                name='/'.join(path);assert 'lora' in name,name
                value=torch.zeros(spec.shape,device='cuda:0',dtype=torch.float32)
                if name.endswith('_a'):value.normal_(std=.01,generator=torch.Generator(device='cuda:0').manual_seed(2026+ordinal))
                else:assert name.endswith('_b'),name
                desired[path]=jax.dlpack.from_dlpack(value);added.append(name)
        state.replace_by_pure_dict(unflatten_dict(desired));model=nnx.merge(graph,state)
        selected_filter=nnx.All(nnx.Param,lambda p,v:'lora' in '/'.join(map(str,p)) or p[0]=='align_projector')
        self.graph,self.selected,self.frozen=nnx.split(model,selected_filter,...)
        self.selected=jax.tree.map(lambda x:x.astype(jnp.float32),self.selected)
        self.mapping_receipt=dict(original_parameter_entries=len(original_flat),native_extra_lora_entries=len(added),
            all_original_shapes_exact=True,source_root=row['source_root'],original_precision='published native restore BF16',
            adaptation='native LoRA trunk16/alpha16 and expert32/alpha32; A std.01 fixed2026+sorted-path ordinal; B zero; native SF projector FP32',
            full_native_objective='mean32D flow matching MSE +0.2 native masked cosine VGGT spatial alignment',
            new_modules=added,configuration={k:dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v for k,v in vars(self.config).items()})
        def predict(selected,frozen,observation,keys):
            model=nnx.merge(self.graph,selected,frozen);model.eval()
            def one(obs,key):
                batched=jax.tree.map(lambda x:x[None],obs)
                return model.sample_actions(key,batched,num_steps=10)[0]
            return jax.vmap(one)(observation,keys)
        self.predict_native=jax.jit(predict)
        def baseline_predict(state,observation,keys):
            model=nnx.merge(baseline_graph,state);model.eval()
            return jax.vmap(lambda obs,key:model.sample_actions(key,jax.tree.map(lambda x:x[None],obs),num_steps=10)[0])(observation,keys)
        self.predict_baseline=jax.jit(baseline_predict)
        def objective(selected,frozen,observation,actions,features,mask,key):
            model=nnx.merge(self.graph,selected,frozen);model.train()
            total,flow,spatial=model.compute_align_losses(key,observation,actions,features,mask,train=True)
            return total,(flow,spatial)
        self.gradient=jax.jit(jax.value_and_grad(objective,argnums=0,has_aux=True))

    def prepare_normalized(self,*args,**kwargs):
        from .pi_runtime import make_batch
        return make_batch(self.asset,*args,**kwargs)

    @staticmethod
    def to_jax(value):
        import jax
        value=value.detach().contiguous()
        # A contiguous one-row view can still start inside Torch storage.
        # XLA kernels require aligned device buffers, including bool masks.
        if value.data_ptr()%128:value=value.clone(memory_format=torch.contiguous_format)
        return jax.dlpack.from_dlpack(value)

    def observation(self,batch):
        import jax.numpy as jnp
        from openpi.models.model import Observation
        return Observation(images={k:self.to_jax(v).astype(jnp.float32)/255*2-1 for k,v in batch.images.items()},
            image_masks={k:self.to_jax(v) for k,v in batch.image_masks.items()},
            state=self.to_jax(batch.state),tokenized_prompt=self.to_jax(batch.tokens),
            tokenized_prompt_mask=self.to_jax(batch.token_mask))
