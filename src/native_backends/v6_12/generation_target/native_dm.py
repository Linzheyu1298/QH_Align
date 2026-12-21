"""DM0 raw velocity is separate from its next-state/time solver return tuple."""
from contextlib import contextmanager
import inspect
import torch
from ..hidden_alignment.capture import ActionHidden

class DM0GenerationCapture(ActionHidden):
    def __init__(self,adapter,mid):
        ActionHidden.__init__(self,adapter,mid)
        self.indices=[i for i,v in enumerate(adapter.native_dimension_mask) if v]
        self.effective_width=len(self.indices);self.prediction_type='flow_derivative'

    @contextmanager
    def capture(self):
        self.calls=0;self.nodes=[];self.noises=[];self.values={};self.live_h=None;self.live_y=None
        method=self.core._denoise_step;signature=inspect.signature(method)
        def head(module,args):self.live_h=self.select(args[0]).detach().clone()
        def output(module,args,value):self.live_y=value.detach().clone()
        handles=[self.head.register_forward_pre_hook(head),self.head.register_forward_hook(output)]
        def call(*args,**kwargs):
            bound=signature.bind_partial(*args,**kwargs).arguments;x=bound['x_t'].detach().clone();t=bound['time'].detach().clone()
            if not self.noises:self.noises=[x.clone()]
            result=method(*args,**kwargs)
            self.nodes.append(dict(g=self.calls,t=t,x=x,H=self.live_h,Y=self.live_y));self.calls+=1
            return result
        self.core._denoise_step=call
        try:
            yield self
            if self.calls!=10:raise RuntimeError('DM0 native denoiser NFE')
        finally:
            self.core._denoise_step=method
            for h in handles:h.remove()

    def selected(self):return [self.nodes[g] for g in (0,4,9)]
    def effective(self,value):return value[...,self.indices]
    def clean_estimate(self,node):return node['x']-node['t'].float().reshape(-1)[0]*node['Y']

    def native_to_physical(self,U,item):
        from ..dm0 import pack
        state=pack(item['states']['joint'].cuda(),item['states']['ee'].cuda())
        return self.adapter.decode(U,state[None])

    def expert_native(self,item):
        from ..dm0 import pack
        state=pack(item['states']['joint'].cuda(),item['states']['ee'].cuda())
        action=pack(item['actions']['joint'][:50].cuda(),item['actions']['ee'][:50].cuda())
        return self.adapter.normalize(action-state[None]*self.adapter.delta_mask,'action')

    def oracle_checks(self):
        import ast,textwrap
        tree=ast.parse(textwrap.dedent(inspect.getsource(self.core.forward)))
        nodes=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('x_t','u_t') for t in n.targets)]
        if len(nodes)!=2:raise RuntimeError('DM0 native training source interpolation changed')
        program=compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),inspect.getsourcefile(self.core.forward),'exec');rows=[]
        for dtype in (torch.float32,torch.bfloat16):
            a=torch.randn((2,50,32),device='cuda',dtype=dtype);eps=torch.randn_like(a);t=torch.rand((2,),device='cuda',dtype=dtype)
            scope=dict(actions=a,noise=eps,time_expanded=t[:,None,None]);exec(program,{},scope)
            U=scope['x_t']-t[:,None,None]*scope['u_t'];rel=(U.float()-a.float()).norm()/a.float().norm();tol=1e-5 if dtype==torch.float32 else .025
            if float(rel)>tol:raise RuntimeError('DM0 native oracle failed')
            rows.append(dict(model_id=self.mid,dtype=str(dtype),native_shape=list(a.shape),relative_L2=float(rel),max_abs=float((U.float()-a.float()).abs().max()),
                tolerance_relative_L2=tol,passed=True,actual_native_training_function=inspect.getsourcefile(self.core.forward),
                interpolation_source=ast.unparse(ast.Module(body=nodes,type_ignores=[]))))
        return rows

    def generation_contract(self):
        return dict(model_id=self.mid,native_class=type(self.core).__module__+'.'+type(self.core).__qualname__,
            actual_call_file=inspect.getsourcefile(self.core._denoise_step),actual_call_function='_denoise_step',
            training_source_file=inspect.getsourcefile(self.core.forward),training_source_function='native forward',
            scheduler='native Euler derivative into x_next; returned next-state tuple kept distinct from raw Y',prediction_type=self.prediction_type,
            training_path='x=t*noise+(1-t)*actions; target=noise-actions',time_direction='noise1_to_clean0',
            alpha='1-t',sigma='t',alpha_dot=-1.,sigma_dot=1.,U_formula='x-t*Y',native_horizon=50,NFE=10,H_width=1024,
            native_action_channels=32,effective_channels=self.indices,padding_channels=[i for i in range(32) if i not in self.indices],
            H_module='model.action_out_proj input',H_position='original merged expert final residual',
            source_checkpoint=str(self.adapter.init_path),normalization='native packed32 min/max and state-relative transform; grippers6/20 absolute',
            physical_unit='EE16, xyz metres and native wxyz quaternion/grippers',solver_consumes='native action_out_proj raw derivative',
            code_revision='dm0_hooks',acceptance_status='native_capture')
