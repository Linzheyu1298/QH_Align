"""Full native KinRT four-expert origin construction and original R0 inference."""
from __future__ import annotations
import dataclasses
import sys
from pathlib import Path
import torch
from .pi_specialized_runtime import SpecializedPiRuntime


def kinrt_configuration(lora=False):
    from openpi.models.pi0_config import Pi0Config
    kwargs=dict(pi05=True,action_horizon=50,action_expert_num_moe_experts=4,
        action_expert_num_experts_per_tok=1,action_expert_router_aux_loss_coef=0.,
        action_expert_router_entropy_loss_coef=0.,action_expert_router_input='pooled',
        action_expert_router_type='dense',action_expert_routing_contrastive_loss_coef=0.,
        action_expert_dead_expert_loss_coef=0.,action_expert_router_supervised_loss_coef=.05,
        action_expert_router_action_loss_weight_coef=0.)
    if lora:kwargs.update(paligemma_variant='gemma_2b_lora',action_expert_variant='gemma_300m_lora',
        paligemma_lora_rank=32,action_expert_lora_rank=64)
    return Pi0Config(**kwargs)


class KinRTNativeR0Runtime(SpecializedPiRuntime):
    def __init__(self,row,device='cuda:0'):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from flax.traverse_util import flatten_dict,unflatten_dict
        assert device=='cuda:0' and jax.default_backend()=='gpu' and len(jax.devices())==1
        sys.path.insert(0,str(Path(row['source_root'])/'src'))
        from openpi.models import model as native_model
        from openpi.training import weight_loaders
        self.asset=row;self.config=kinrt_configuration();self.optimizer=None
        abstract=nnx.eval_shape(self.config.create,jax.random.key(2026))
        self.graph,state=nnx.split(abstract)
        shapes=flatten_dict(state.to_pure_dict(),sep='/')
        rules={}
        if row['origin']=='base':
            original=native_model.restore_params(row['params_root'],dtype=jnp.float32)
            @jax.jit
            def new_router():
                full=self.config.create(jax.random.key(2026));_,s=nnx.split(full)
                return s.to_pure_dict()['PaliGemma']['llm']['global_router_1']
            router=jax.block_until_ready(new_router())
            reference={k:jax.ShapeDtypeStruct(v.shape,jnp.bfloat16) for k,v in shapes.items()}
            reference.update({'PaliGemma/llm/global_router_1/'+k:v.astype(jnp.bfloat16)
                for k,v in flatten_dict(router,sep='/').items()})
            ordinals={key:i for i,key in enumerate(sorted(reference))}
            original_restore=native_model.restore_params
            original_download=weight_loaders.download.maybe_download
            original_missing=weight_loaders._init_missing_param_from_loaded
            def initialize_missing(key,*,flat_loaded,flat_ref):
                source_key=weight_loaders._shared_ffn_key_for_moe_expert(key)
                if source_key is None or source_key not in flat_loaded:return None
                source=flat_loaded[source_key];ref=flat_ref[key]
                if source.shape!=ref.shape:return None
                original_torch=torch.from_dlpack(source).float()
                seed=2026+ordinals[key]
                noise=torch.randn(original_torch.shape,device='cuda:0',dtype=torch.float32,
                    generator=torch.Generator(device='cuda:0').manual_seed(seed))
                initialized=(original_torch+noise*(original_torch.std(correction=0)*1e-3)).to(torch.bfloat16)
                rules[key]=dict(source=source_key,seed=seed,population_sd_scale=.001,
                    native_loader=True,seed_rule='2026 + sorted complete native path ordinal')
                return jax.dlpack.from_dlpack(initialized)
            native_model.restore_params=lambda *a,**kw:original
            weight_loaders.download.maybe_download=lambda path:Path(path)
            weight_loaders._init_missing_param_from_loaded=initialize_missing
            try:
                assembled=weight_loaders.CheckpointWeightLoader(row['params_root']).load(unflatten_dict(reference,sep='/'))
            finally:
                native_model.restore_params=original_restore
                weight_loaders.download.maybe_download=original_download
                weight_loaders._init_missing_param_from_loaded=original_missing
            assert len(rules)==8 and len(router)==2
            del original,reference
        else:assembled=native_model.restore_params(row['params_root'],dtype=jnp.bfloat16)
        flat=flatten_dict(assembled,sep='/')
        assert set(flat)==set(shapes),(sorted(set(shapes)-set(flat)),sorted(set(flat)-set(shapes)))
        assert all(flat[k].shape==v.shape for k,v in shapes.items())
        assert all(hasattr(v,'dtype') and v.dtype==jnp.bfloat16 for v in flat.values())
        state.replace_by_pure_dict(assembled);self.state=state
        self.mapping_receipt=dict(native_identity='complete Full35/K4 four experts Top1 pooled dense native router',
            original_native_entries=len(flat),native_parameters=sum(v.size for v in flat.values()),
            full_shape_match=True,source_root=row['source_root'],source_revision='590d52802cde804cdc2d0ccb672c1a3a90d76f91',
            base_loader='official CheckpointWeightLoader; original FFN copy with0.001 population-SD Gaussian noise',
            initialization_seed=2026,new_router='cfg.create(key2026)',
            expert_initialization_rules=rules,precision='published native policy restore BF16',
            initialization_compatibility='explicit Torch seed sequence',
            configuration=dataclasses.asdict(self.config),native_fewshot_ready=False,
            dependency='router labels require old-to-fixed source-frame mapping')
        original_graph=self.graph
        def predict(state,observation,keys):
            model=nnx.merge(original_graph,state);model.eval()
            return jax.vmap(lambda obs,key:model.sample_actions(key,jax.tree.map(lambda x:x[None],obs),num_steps=10)[0])(observation,keys)
        self.predict_native=jax.jit(predict)

    def enable_fewshot(self):
        import jax
        import jax.numpy as jnp
        from flax import nnx
        from flax.traverse_util import flatten_dict,unflatten_dict
        self.baseline_graph=self.graph;self.baseline_state=self.state;self.predict_baseline=self.predict_native
        config=kinrt_configuration(lora=True)
        abstract=nnx.eval_shape(config.create,jax.random.key(2026));graph,state=nnx.split(abstract)
        expected=flatten_dict(state.to_pure_dict());original=flatten_dict(self.state.to_pure_dict());added=[]
        assert not (set(original)-set(expected))
        for ordinal,(path,spec) in enumerate(sorted(expected.items())):
            if path in original:
                assert spec.shape==original[path].shape
                expected[path]=original[path]
            else:
                name='/'.join(path);assert 'lora' in name,name
                value=torch.zeros(spec.shape,device='cuda:0',dtype=torch.float32)
                if name.endswith('_a'):value.normal_(std=.01,generator=torch.Generator(device='cuda:0').manual_seed(2026+ordinal))
                else:assert name.endswith('_b'),name
                expected[path]=jax.dlpack.from_dlpack(value);added.append(name)
        state.replace_by_pure_dict(unflatten_dict(expected));model=nnx.merge(graph,state)
        selected_filter=nnx.All(nnx.Param,lambda p,v:'lora' in '/'.join(map(str,p)) or 'global_router_1' in p)
        self.graph,self.selected,self.frozen=nnx.split(model,selected_filter,...)
        self.selected=jax.tree.map(lambda x:x.astype(jnp.float32),self.selected)
        self.state=None;self.config=config
        self.mapping_receipt.update(fewshot_configuration=dataclasses.asdict(config),
            fewshot_modules='native zero-output LoRA on VLM and all four experts; complete existing dense router FP32',
            native_lora_entries=len(added),new_lora_paths=added,native_fewshot_ready=True,
            dependency='retained-action-frame mapping connected to int32 class IDs')
        def predict(selected,frozen,observation,keys):
            model=nnx.merge(self.graph,selected,frozen);model.eval()
            return jax.vmap(lambda obs,key:model.sample_actions(key,jax.tree.map(lambda x:x[None],obs),num_steps=10)[0])(observation,keys)
        self.predict_native=jax.jit(predict)
        def objective(selected,frozen,observation,actions,key):
            model=nnx.merge(self.graph,selected,frozen);model.train()
            total,info=model.compute_loss_with_info(key,observation,actions,train=True)
            return jnp.mean(total),(info['action_loss'],info['router_supervised_loss'],info['router_supervised_accuracy'])
        self.gradient=jax.jit(jax.value_and_grad(objective,argnums=0,has_aux=True))
