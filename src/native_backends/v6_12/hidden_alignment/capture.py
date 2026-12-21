"""Scoped, model-specific action-residual taps on the accepted native forward."""
from contextlib import contextmanager
import inspect
import math
import types
import torch


def tensor(value):
    return value[0] if isinstance(value, (tuple, list)) else value


class ActionHidden:
    def __init__(self, adapter, mid):
        self.adapter=adapter; self.mid=mid; p=adapter.policy
        self.slice='last'; self.head_method=None; self.manual=None
        if mid in (1,4):
            self.core=p; self.head=p.action_out_proj
            self.layers=p.paligemma_with_expert.gemma_expert.model.layers
            self.horizon=p.config.action_horizon; self.time_method='denoise_step'
        elif mid==2:
            self.core=p.transformer; self.head=p.transformer.action_decoder
            self.layers=p.transformer.blocks; self.horizon=adapter.horizon
            self.slice='first'; self.time_method='forward'
        elif mid==3:
            self.core=p.model.action_expert; self.head=self.core.final_layer.linear
            self.layers=self.core.blocks; self.horizon=adapter.horizon
            self.time_method='forward_with_context'
        elif mid==5:
            self.core=p.action_head.model; self.head=self.core.proj_out_2
            self.layers=self.core.transformer_blocks; self.horizon=adapter.native_head_horizon
            self.time_method='forward'
        elif mid==7:
            self.core=p.native.language_model.model; self.head=p.action_head
            self.head_method='predict_action'; self.layers=self.core.layers
            self.horizon=25; self.time_method=None; self.slice='oft'
        elif mid==8:
            self.core=p.model; self.head=self.core.action_out_proj
            expert=self.core.qwen3_vl_with_expert.act_expert
            self.layers=expert.layers if hasattr(expert,'layers') else expert.model.layers
            self.horizon=p.config.chunk_size; self.time_method='denoise_step'
        elif mid==10:
            self.core=p.model; self.head=self.core.action_out_proj
            expert=self.core.qwen3_5_with_expert.action_expert
            self.layers=expert.layers if hasattr(expert,'layers') else expert.model.layers
            self.horizon=p.config.chunk_size; self.time_method='denoise_step'
        elif mid==11:
            self.core=p.model if hasattr(p,'model') else p
            self.head=self.core.action_expert.output_proj; self.layers=self.core.action_expert.layers
            self.horizon=adapter.horizon; self.time_method=None
        elif mid==12:
            self.core=p; self.head=p.final_layer; self.layers=p.action_model.layers
            self.horizon=p.action_chunk_size; self.time_method=None
        elif mid==13:
            self.core=p; self.head=p.model.action_out_proj; self.layers=p.model.action_expert.model.layers
            self.horizon=p.config.chunk_size; self.time_method='_denoise_step'; self.manual='_compute_merged_layer'
        elif mid==9:
            self.core=p.model; self.head=self.core.action_decoder
            self.layers=self.core.joint_model.mixtures['action'].layers; self.horizon=adapter.horizon; self.time_method=None
            self.manual='next_input_residual'
        else: raise ValueError(mid)
        self.layer_index=math.ceil(len(self.layers)/2)-1
        self.contract=dict(model_id=mid, native_class=type(p).__module__+'.'+type(p).__qualname__,
            backend=adapter.initialization.get('backend','native_torch'),
            source_file=inspect.getsourcefile(type(self.core)), source_revision='native_initialization',
            head_source_file=inspect.getsourcefile(type(self.head)),
            head_path=next((n for n,m in p.named_modules() if m is self.head),str(self.head_method)),
            layer_path=next((n for n,m in p.named_modules() if m is self.layers[self.layer_index]),None),
            action_branch_depth=len(self.layers),layer_index=self.layer_index,layer_number=self.layer_index+1,
            native_horizon=self.horizon,action_token_slice=self.slice,
            physical_action_slots=list(range(min(adapter.horizon,16))),
            token_to_action_index=[i//14 for i in range(350)] if mid==7 else list(range(self.horizon)),
            coordinate_token_index=[i%14 for i in range(350)] if mid==7 else None,
            norm_and_modulation='unchanged native complete residual at the designated head input',
            hidden_geometry='native_hidden', generation_axis='single VLM action regression' if mid==7 else
                'native clean-action iteration' if mid==2 else 'native DPM-Solver' if mid==12 else 'native flow matching',
            buffer='detached independent GPU clone at selected calls; final buffer copied at each actual call',
            structural_sites={'pre_call1':'single-call regression: unavailable','pre_call_last':'same as pre_call0: deduplicated'} if mid==7 else {})

    def select(self, value, mid=False):
        value=tensor(value)
        if self.slice=='oft':
            if mid:
                # The exact current native continuous path appends 350 action
                # slots and its terminal token. No observation token is pooled.
                value=value[:,-351:-1]
            if value.shape[1]!=350: raise ValueError(('OFT coordinate token count',value.shape))
            return value.reshape(value.shape[0],25,14*value.shape[-1])
        if self.slice=='first': return value[:,:self.horizon]
        return value[:,-self.horizon:]

    @contextmanager
    def capture(self):
        self.values={}; self.calls=0; self.mid_calls=0; self.schedule=[]; self.current_time=None;self.declared_times=[];self.noises=[]
        handles=[]; patches=[]
        def patch(obj,name,replacement):
            original=getattr(obj,name); patches.append((obj,name,original)); setattr(obj,name,replacement(original))
        def head(value):
            selected=self.select(value).detach()
            g=self.calls
            if g==0:self.values['pre_call0']=selected.clone()
            if g==1:self.values['pre_call1']=selected.clone()
            self.values['pre_call_last']=selected.clone()
            native_time=self.declared_times[g] if len(self.declared_times)>g else self.current_time
            self.schedule.append(dict(generation_call_index=g,time=native_time,branch_id='conditional',solver_step_index=g))
            self.calls+=1
        def head_hook(module,args,kwargs):
            value=args[0] if args else next(v for v in kwargs.values() if isinstance(v,torch.Tensor))
            head(value)
        def middle_value(value):
            if value is None:return
            if self.mid_calls==0:self.values['mid_call0']=self.select(value,mid=True).detach().clone()
            self.mid_calls+=1
        def middle_hook(module,args,output):middle_value(output)
        def timing(original):
            signature=inspect.signature(original)
            def call(*args,**kwargs):
                bound=signature.bind_partial(*args,**kwargs).arguments
                for key in ('timestep','timesteps','time','t','time_cond'):
                    value=bound.get(key)
                    if isinstance(value,torch.Tensor) and value.numel()<=8:self.current_time=value.detach().clone();break
                return original(*args,**kwargs)
            return call
        try:
            time_module=(self.core.time_embed[0] if self.mid==3 else self.core.time_embedding if self.mid==9 else
                self.core.action_expert.time_embedding if self.mid==11 else self.core.time_embedder if self.mid==12 else None)
            if time_module is not None:
                def clock(module,args):self.declared_times.append(args[0].detach().clone())
                handles.append(time_module.register_forward_pre_hook(clock))
            def noise_wrapper(original):
                def call(*args,**kwargs):
                    value=original(*args,**kwargs)
                    if isinstance(value,torch.Tensor) and value.ndim in (2,3) and 16<=value.shape[-2]<=64 and 8<=value.shape[-1]<=200:
                        self.noises.append(value.detach().clone())
                    return value
                return call
            patch(torch,'randn',noise_wrapper);patch(torch,'randn_like',noise_wrapper)
            patch(torch,'normal',noise_wrapper)
            if self.head_method:
                def wrapper(original):
                    def call(value,*args,**kwargs):head(value);return original(value,*args,**kwargs)
                    return call
                patch(self.head,self.head_method,wrapper)
            else:handles.append(self.head.register_forward_pre_hook(head_hook,with_kwargs=True))
            if self.manual=='next_input_residual':
                # The native mixture manually calls submodules. The next
                # block's first normalization receives the previous complete
                # residual unchanged. Its tied proprio call is a single token.
                def next_input(module,args,kwargs):
                    value=args[0] if args else kwargs.get('hidden_states')
                    if value is not None and value.shape[1]>=self.horizon:middle_value(value)
                handles.append(self.layers[self.layer_index+1].input_layernorm.register_forward_pre_hook(next_input,with_kwargs=True))
                self.contract['mid_boundary']='next block input_layernorm input, unchanged previous complete residual; single-token proprio excluded'
            elif self.manual:
                def merged(original):
                    def call(*args,**kwargs):
                        result=original(*args,**kwargs)
                        layer=kwargs.get('layer_idx',args[0] if args else None)
                        if layer==self.layer_index and len(result)>1:middle_value(result[1])
                        return result
                    return call
                patch(self.core,self.manual,merged)
            else: handles.append(self.layers[self.layer_index].register_forward_hook(middle_hook))
            if self.time_method:patch(self.core,self.time_method,timing)
            yield self
            if not self.calls or 'mid_call0' not in self.values:
                raise RuntimeError(('actual hidden tap missing',self.mid,self.calls,self.mid_calls,list(self.values)))
            if self.calls==1:self.values.pop('pre_call_last',None)
            for key,value in self.values.items():
                if value.shape[1]<16 or not bool(torch.isfinite(value).all()):raise RuntimeError(('hidden shape/finite',key,value.shape))
        finally:
            for handle in handles:handle.remove()
            for obj,name,original in reversed(patches):setattr(obj,name,original)

    def receipt(self):
        schedule=[dict(r,time=r['time'].float().reshape(-1).cpu().tolist() if isinstance(r['time'],torch.Tensor) else r['time']) for r in self.schedule]
        return dict(**self.contract, actual_network_evaluations=self.calls,mid_hits=self.mid_calls,
            shapes={k:list(v.shape) for k,v in self.values.items()},schedule=schedule,
            native_noise_shapes=[list(v.shape) for v in self.noises],noise_draws_observed=len(self.noises),
            native_noise_dtypes=[str(v.dtype) for v in self.noises],
            hidden_norms={k:dict(min=float(v.float().norm(dim=-1).min()),max=float(v.float().norm(dim=-1).max())) for k,v in self.values.items()})
