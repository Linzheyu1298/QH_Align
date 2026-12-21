"""Auxiliary JAX captures preserve the original sampler expressions and loops."""
import ast
from contextlib import contextmanager
import inspect
import textwrap
import sys
import functools


def compile_function(original, transform):
    module=ast.parse(textwrap.dedent(inspect.getsource(original)))
    function=module.body[0];function.decorator_list=[]
    transform(function)
    ast.fix_missing_locations(module)
    scope=dict(vars(sys.modules[inspect.unwrap(original).__module__]))
    exec(compile(module,inspect.getsourcefile(original),'exec'),scope)
    return scope[function.name]


def statements(source):return ast.parse(source).body


def patched_sample(model,mid):
    original=type(model).sample_actions if mid==14 else type(model)._sample_actions_core
    def transform(function):
        for node in ast.walk(function):
            if isinstance(node,ast.FunctionDef) and node.name in ('step','denoise_step'):
                node.body[0]=statements('x_t, time, _hi, _h0, _h1, _hl, _hm, _hs = carry')[0]
                for s in node.body:
                    if isinstance(s,ast.Assign) and isinstance(s.value,ast.Call) and isinstance(s.value.func,ast.Attribute) and s.value.func.attr=='llm':
                        target=s.targets[0]
                        target.elts.append(ast.Name(id='_hidden_mid',ctx=ast.Store()))
                        if mid==14:
                            s.value.keywords.append(ast.keyword(arg='hidden_capture',value=ast.Call(
                                func=ast.Name(id='_hidden_spec',ctx=ast.Load()),args=[],keywords=[])))
                final=node.body[-1]
                update=statements('_hv = suffix_out[:, -self.action_horizon:]; _mv = _hidden_mid[:, -self.action_horizon:]')
                newcarry=ast.parse('(x_t + dt * v_t, time + dt, _hi+1, jnp.where(_hi==0,_hv,_h0), jnp.where(_hi==1,_hv,_h1), _hv, jnp.where(_hi==0,_mv,_hm), _hs.at[_hi].set(time))',mode='eval').body
                final.value=newcarry if mid==14 else ast.Tuple(elts=[newcarry,ast.Name(id='router_info',ctx=ast.Load())],ctx=ast.Load())
                node.body[-1:-1]=update
            elif isinstance(node,ast.FunctionDef) and node.name=='cond':
                node.body[0]=statements('x_t, time, *_unused_hidden = carry')[0]
        for i,node in enumerate(function.body):
            if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='while_loop':
                node.targets=[ast.Tuple(elts=[ast.Name(id=s,ctx=ast.Store()) for s in ('x_0','_ht','_hc','_h0','_h1','_hl','_hm','_hs')],ctx=ast.Store())]
                node.value.args[-1]=ast.parse('(noise,1.0,jnp.array(0,jnp.int32),_hz,_hz,_hz,_hz,jnp.zeros((num_steps,),dtype=jnp.float32))',mode='eval').body
                function.body[i:i]=statements('_hz = jnp.zeros((batch_size,self.action_horizon,self.action_out_proj.kernel.shape[0]),dtype=jnp.bfloat16)')
                break
        function.body[-1]=statements('return x_0, jnp.stack((_h0,_h1,_hl,_hm)), _hc, _hs')[0]
    fn=compile_function(original,transform)
    if mid==14:
        from openpi.models.gemma import HiddenCaptureSpec
        # The native expert width/depth is frozen by its original model config.
        from openpi.models import gemma
        expert=gemma.get_config(model.action_expert_variant) if hasattr(model,'action_expert_variant') else None
        depth=18 if expert is None else expert.depth
        fn.__globals__['_hidden_spec']=lambda:HiddenCaptureSpec(expert_index=1,layer_index=(depth+1)//2-1,token_count=None)
    return fn.__get__(model,type(model))


@contextmanager
def kinrt_middle():
    """Carry only the selected complete residual through the existing layer scan."""
    import jax.numpy as jnp
    from openpi.models import gemma
    original_block=gemma.Block.__call__;original_module=gemma.Module.__call__
    depth=gemma.get_config('gemma_300m').depth
    layer=(depth+1)//2-1
    @functools.wraps(original_block)
    def block(self,xs,*args,**kwargs):
        if isinstance(xs,tuple) and isinstance(xs[0],list):
            hidden_inputs,(index,captured)=xs
            result,aux=original_block(self,hidden_inputs,*args,**kwargs)
            captured=jnp.where(index==layer,result[1],captured)
            return (result,(index+1,captured)),aux
        return original_block(self,xs,*args,**kwargs)
    def transform(function):
        for i,node in enumerate(function.body):
            if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='layers':
                oldtarget=node.targets[0]
                node.targets=[ast.Name(id='_hidden_result',ctx=ast.Store())]
                node.value.args[0]=ast.parse('(embedded,_hidden_state) if _hidden_has_suffix else embedded',mode='eval').body
                before=statements('_hidden_has_suffix=embedded[1] is not None\n_hidden_state=(jnp.array(0,jnp.int32),jnp.zeros_like(embedded[1])) if _hidden_has_suffix else None')
                after=statements('if _hidden_has_suffix:\n (embedded,_hidden_state),(kv_cache,moe_aux_losses,router_info)=_hidden_result\nelse:\n embedded,(kv_cache,moe_aux_losses,router_info)=_hidden_result')
                function.body[i:i+1]=before+[node]+after
                break
        ret=function.body[-1]
        ret.value=ast.IfExp(test=ast.Name(id='_hidden_has_suffix',ctx=ast.Load()),body=ast.Tuple(elts=[*ret.value.elts,
            ast.Subscript(value=ast.Name(id='_hidden_state',ctx=ast.Load()),slice=ast.Constant(1),ctx=ast.Load())],ctx=ast.Load()),orelse=ret.value)
    replacement=compile_function(original_module,transform)
    try:
        gemma.Block.__call__=block;gemma.Module.__call__=replacement
        yield
    finally:gemma.Block.__call__=original_block;gemma.Module.__call__=original_module


@contextmanager
def sampler(model,mid):
    from contextlib import nullcontext
    with kinrt_middle() if mid==15 else nullcontext():
        yield patched_sample(model,mid)


class JaxActionHidden:
    def __init__(self,adapter,mid):
        from ..triangle.jax_readout import JaxPrefixReadout
        self.reader=JaxPrefixReadout(adapter,mid,action_hidden=True)
        self.adapter=adapter;self.mid=mid;self.horizon=adapter.horizon;self.layer_index=8
        self.contract=dict(model_id=mid,backend='original specialized_native_openpi JAX',
            native_class='original openpi.models.pi0.Pi0',action_branch_depth=18,
            layer_index=8,layer_number=9,native_horizon=self.horizon,
            head_path='action_out_proj input; action suffix after native final RMS/time conditioning',
            middle='expert1 complete block9 returned through native layer scan',
            generation_axis='native flow matching',hidden_geometry='native_hidden',
            source_file=str(adapter.initialization.get('native_recipe_source',adapter.init_path)),
            auxiliary='only four selected action residual buffers in original while-loop carry; original solver expressions preserved')
    @contextmanager
    def capture(self):
        yield self
        import torch
        self.values={name:self.reader.action_values[:,i].clone() for i,name in enumerate(('pre_call0','pre_call1','pre_call_last','mid_call0'))}
        self.calls=self.reader.action_call_count
        if self.calls!=10 or any(not bool(torch.isfinite(v).all()) for v in self.values.values()):
            raise RuntimeError('native JAX selected tap count/finite')
    def receipt(self):
        return dict(**self.contract,actual_network_evaluations=self.calls,mid_hits=self.calls,
            shapes={k:list(v.shape) for k,v in self.values.items()},
            schedule=[dict(generation_call_index=i,native_time=float(self.reader.action_native_times[0,i]),dt=-.1,solver_step_index=i,branch_id='conditional') for i in range(self.calls)])
