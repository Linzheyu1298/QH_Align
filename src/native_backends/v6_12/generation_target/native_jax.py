"""Carry actual native JAX H/x/Y/time/noise as auxiliary sampler results."""
import ast
import copy
from contextlib import contextmanager
import inspect
import textwrap
import torch
from ..hidden_alignment.jax_capture import compile_function,statements

@contextmanager
def sampler(model,mid):
    original=type(model).sample_actions if mid==14 else type(model)._sample_actions_core
    def transform(function):
        for node in ast.walk(function):
            if isinstance(node,ast.FunctionDef) and node.name in ('step','denoise_step'):
                node.body[0]=statements('x_t, time, _gi, _gh, _gx, _gy, _gt, _gn = carry')[0]
                final=node.body[-1]
                native_return=copy.deepcopy(final.value if mid==14 else final.value.elts[0])
                if not isinstance(native_return,ast.Tuple) or len(native_return.elts)!=2:raise RuntimeError('native JAX solver return contract')
                additions=ast.parse('(_gi+1,_gh.at[_gi].set(suffix_out[:, -self.action_horizon:]),_gx.at[_gi].set(x_t),_gy.at[_gi].set(v_t),_gt.at[_gi].set(time))',mode='eval').body.elts
                native_next=ast.parse('_gn.at[_gi].set(0)',mode='eval').body
                native_next.args[0]=copy.deepcopy(native_return.elts[0]);additions.append(native_next)
                extended=ast.Tuple(elts=[*native_return.elts,*additions],ctx=ast.Load())
                final.value=extended if mid==14 else ast.Tuple(elts=[extended,copy.deepcopy(final.value.elts[1])],ctx=ast.Load())
            elif isinstance(node,ast.FunctionDef) and node.name=='cond':
                node.body[0]=statements('x_t, time, *_unused = carry')[0]
        for i,node in enumerate(function.body):
            if isinstance(node,ast.Assign) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='while_loop':
                node.targets=[ast.Tuple(elts=[ast.Name(id=n,ctx=ast.Store()) for n in ('x_0','_time','_gi','_gh','_gx','_gy','_gt','_gn')],ctx=ast.Store())]
                node.value.args[-1]=ast.parse('(noise,1.0,jnp.array(0,jnp.int32),_gh0,_gx0,_gx0,jnp.zeros((num_steps,),dtype=jnp.float32),_gx0)',mode='eval').body
                function.body[i:i]=statements('_gh0=jnp.zeros((num_steps,batch_size,self.action_horizon,self.action_out_proj.kernel.shape[0]),dtype=jnp.bfloat16)\n_gx0=jnp.zeros((num_steps,)+noise.shape,dtype=noise.dtype)')
                break
        else:raise RuntimeError('original JAX while loop not found')
        function.body[-1]=statements('return x_0, (_gh,_gx,_gy,_gt,noise,_gn), _gi, _gt')[0]
    fn=compile_function(original,transform)
    yield fn.__get__(model,type(model))

class Reader:
    def __init__(self,adapter,mid):
        from ..triangle.jax_readout import JaxPrefixReadout
        self.plain=JaxPrefixReadout(adapter,mid)
        self.aux=JaxPrefixReadout(adapter,mid,action_hidden='generation')
        self.enabled=False
    def predict(self,batch,items):return (self.aux if self.enabled else self.plain).predict(batch,items)

class JaxGenerationCapture:
    effective_width=14
    prediction_type='flow_derivative'
    def __init__(self,adapter,mid):
        self.adapter=adapter;self.mid=mid;self.horizon=50;self.reader=Reader(adapter,mid)
    @contextmanager
    def capture(self):
        self.reader.enabled=True
        try:
            yield self
            H,x,Y,t,Q,N=self.reader.aux.generation_values
            self.nodes=[dict(g=g,H=H[:,g],x=x[:,g],Y=Y[:,g],t=t[:,g]) for g in range(10)]
            self.noises=[Q];self.calls=self.reader.aux.action_call_count
            if self.calls!=10:raise RuntimeError('native JAX NFE changed')
            self.solver_witnesses=[]
            for before,after in zip(self.nodes,self.nodes[1:]):
                dt=after['t']-before['t'];expected=before['x']+dt[:,None,None]*before['Y']
                error=(N[:,before['g']]-after['x']).abs().max()
                if float(error)!=0:raise RuntimeError(('native JAX actual solver output/input identity',float(error)))
                self.solver_witnesses.append(dict(g=before['g'],dt=float(dt[0]),actual_solver_max_abs=float(error),
                    FP32_reexpression_max_abs=float((expected-after['x']).abs().max()),
                    consumption='original native x+dt*v expression returned as auxiliary output; original BF16 promotion retained'))
        finally:self.reader.enabled=False
    def selected(self):return [self.nodes[g] for g in (0,4,9)]
    def clean_estimate(self,node):return node['x']-node['t'][:,None,None]*node['Y']
    def native_to_physical(self,U,item):
        physical=self.adapter.unnormalize(U[...,:14].float(),'actions')
        if self.mid==15:physical=physical+item['states']['joint'].cuda()[None,None]*self.adapter.joint_delta_mask
        return physical
    def expert_native(self,item):
        action=item['actions']['joint'][:50].cuda()
        if self.mid==15:action=action-item['states']['joint'].cuda()[None]*self.adapter.joint_delta_mask
        return torch.nn.functional.pad(self.adapter.normalize(action,'actions'),(0,18))
    def oracle_checks(self):
        from openpi.models.pi0 import Pi0
        method=Pi0.compute_loss if self.mid==14 else Pi0.compute_loss_with_info
        tree=ast.parse(textwrap.dedent(inspect.getsource(method)))
        nodes=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('x_t','u_t') for t in n.targets)]
        if len(nodes)!=2:raise RuntimeError('native JAX training interpolation contract')
        program=compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),inspect.getsourcefile(method),'exec')
        import jax
        import jax.numpy as jnp
        rows=[]
        for dtype in (torch.float32,torch.bfloat16):
            a=torch.randn((2,50,32),device='cuda',dtype=dtype);eps=torch.randn_like(a);t=torch.rand((2,1,1),device='cuda',dtype=dtype)
            scope={k:jax.dlpack.from_dlpack(v) for k,v in dict(actions=a,noise=eps,time_expanded=t).items()}
            exec(program,{},scope)
            x=torch.from_dlpack(scope['x_t']);y=torch.from_dlpack(scope['u_t']);U=x-t*y
            rel=(U.float()-a.float()).norm()/a.float().norm();tol=1e-5 if dtype==torch.float32 else .025
            if float(rel)>tol:raise RuntimeError('native JAX oracle roundtrip')
            rows.append(dict(model_id=self.mid,dtype=str(dtype),relative_L2=float(rel),max_abs=float((U.float()-a.float()).abs().max()),
                tolerance_relative_L2=tol,passed=True,native_shape=list(a.shape),actual_native_training_function=inspect.getsourcefile(method),
                interpolation_source=ast.unparse(ast.Module(body=nodes,type_ignores=[]))))
        return rows
    def generation_contract(self):
        from openpi.models.pi0 import Pi0
        method=Pi0.sample_actions if self.mid==14 else Pi0._sample_actions_core
        return dict(model_id=self.mid,native_class='original openpi.models.pi0.Pi0',backend='original specialized_native_openpi JAX',
            actual_call_file=inspect.getsourcefile(method),actual_call_function=method.__name__,
            scheduler='original Euler in native JAX while loop; original expressions retained',prediction_type=self.prediction_type,
            training_path='native compute_loss x=t*noise+(1-t)*action; target=noise-action',time_direction='noise1_to_clean0',
            alpha='1-t',sigma='t',alpha_dot=-1.,sigma_dot=1.,U_formula='x-t*Y',native_horizon=50,NFE=10,H_width=1024,
            native_action_channels=32,effective_channels=list(range(14)),padding_channels=list(range(14,32)),
            H_module='action_out_proj native input',H_position='actual suffix_out after final RMS/time conditioning; state slot excluded',
            source_checkpoint=str(self.adapter.init_path),normalization='native published joint14 quantiles and native KinRT delta mask when present',
            actual_noise='returned original jax.random.normal noise from same native sampler; no replacement draw',
            code_revision='generation_target.native_jax.1',acceptance_status='native_capture')
