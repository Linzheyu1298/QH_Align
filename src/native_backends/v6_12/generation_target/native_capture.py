"""Read-only hooks for native action solvers."""
from contextlib import contextmanager
import inspect
import torch
from ..hidden_alignment.capture import ActionHidden

class PiGenerationCapture(ActionHidden):
    def __init__(self,adapter,mid):
        super().__init__(adapter,mid)
        if mid not in (1,4):raise ValueError('explicit PI flow contract only')
        self.effective_width=14;self.prediction_type='flow_derivative'

    @contextmanager
    def capture(self):
        self.calls=0;self.nodes=[];self.noises=[];self.values={};self.live_h=None
        method=self.core.denoise_step;signature=inspect.signature(method)
        def head(module,args):self.live_h=self.select(args[0]).detach().clone()
        handle=self.head.register_forward_pre_hook(head)
        random_methods={name:getattr(torch,name) for name in ('randn','randn_like','normal')}
        def observe_random(original):
            def draw(*args,**kwargs):
                value=original(*args,**kwargs)
                if isinstance(value,torch.Tensor) and value.ndim==3 and value.shape[-2:]==(self.horizon,32):
                    self.noises.append(value.detach().clone())
                return value
            return draw
        for name,original in random_methods.items():setattr(torch,name,observe_random(original))
        def call(*args,**kwargs):
            bound=signature.bind_partial(*args,**kwargs).arguments
            x=bound['x_t'].detach().clone();t=bound['timestep'].detach().clone()
            y=method(*args,**kwargs)
            self.nodes.append(dict(g=self.calls,t=t,x=x,H=self.live_h,Y=y.detach().clone()))
            self.calls+=1
            return y
        self.core.denoise_step=call
        try:
            yield self
            if self.calls!=10:raise RuntimeError(('PI actual NFE changed',self.calls))
            if not self.noises:self.noises=[self.nodes[0]['x']]
            self.values={'pre_call0':self.nodes[0]['H']}
        finally:
            self.core.denoise_step=method;handle.remove()
            for name,original in random_methods.items():setattr(torch,name,original)

    def selected(self):
        return [self.nodes[g] for g in sorted({0,(self.calls-1)//2,self.calls-1})]

    def native_to_physical(self,U,item):
        a=self.adapter
        return a.unnormalize(U[...,:14].float(),'actions')+item['states']['joint'].to(U.device)[None,None,:]*a.joint_delta_mask

    def clean_estimate(self,node):
        return node['x']-node['t'].float().reshape(-1)[0]*node['Y']

    def expert_native(self,item):
        a=self.adapter;actions=item['actions']['joint'].to('cuda')
        encoded=actions-item['states']['joint'].to('cuda')[None,:]*a.joint_delta_mask
        return torch.nn.functional.pad(a.normalize(encoded,'actions'),(0,18))

    def generation_contract(self):
        p=self.adapter.policy
        return dict(model_id=self.mid,native_class=type(p).__module__+'.'+type(p).__qualname__,
            actual_call_file=inspect.getsourcefile(p.denoise_step),actual_call_function='Pi0Pytorch.denoise_step',
            training_source_file=inspect.getsourcefile(p.forward_from_prefix_cache),
            training_source_function='Pi0Pytorch.forward_from_prefix_cache',
            scheduler='unchanged native Euler: dt=-1/num_steps; native time1 to0',prediction_type='flow_derivative',
            training_path='x_t=t*noise+(1-t)*actions; target=noise-actions',time_direction='noise1_to_clean0',
            alpha='1-t',sigma='t',alpha_dot=-1.,sigma_dot=1.,U_formula='x_t-t*Y',
            solver_consumes='native action_out_proj output; x_next=x+dt*Y',
            H_module=self.contract_legacy['head_path'] if hasattr(self,'contract_legacy') else 'action_out_proj input',
            H_position='native final expert norm and time modulation retained; source-state token excluded',
            native_horizon=50,NFE=10,H_width=1024,native_action_channels=32,
            effective_channels=list(range(14)),padding_channels=list(range(14,32)),
            physical_action_contract='joint12 angle deltas to observed state; absolute grippers6,13',
            native_unit='published fixed normalized delta joints and absolute grippers',
            physical_unit='native robot joint angle and native absolute gripper units',
            normalization=self.adapter.initialization['normalization'],
            state_action_stats_source=str(self.adapter.stats_payload),
            code_revision='openpi_hooks',
            source_checkpoint=str(self.adapter.init_path),acceptance_status='native_capture')


class XVLAGenerationCapture(ActionHidden):
    """X-VLA predicts a clean sample, including native gripper-logit decoding."""
    def __init__(self,adapter,mid):
        super().__init__(adapter,mid)
        self.effective_width=20;self.prediction_type='sample_with_gripper_logits'

    @contextmanager
    def capture(self):
        self.calls=0;self.nodes=[];self.noises=[];self.values={};self.live_h=None
        method=self.core.forward;signature=inspect.signature(method)
        original_randn=torch.randn
        def randn(*args,**kwargs):
            value=original_randn(*args,**kwargs)
            if value.ndim==3 and value.shape[-2:]==(30,20):self.noises.append(value.detach().clone())
            return value
        def head(module,args):self.live_h=self.select(args[0]).detach().clone()
        handle=self.head.register_forward_pre_hook(head)
        def call(*args,**kwargs):
            bound=signature.bind_partial(*args,**kwargs).arguments
            x=bound['action_with_noise'].detach().clone();t=bound['t'].detach().clone()
            y=method(*args,**kwargs)
            self.nodes.append(dict(g=self.calls,t=t,x=x,H=self.live_h,Y=y.detach().clone()))
            self.calls+=1;return y
        self.core.forward=call;torch.randn=randn
        try:
            yield self
            if self.calls!=10 or len(self.noises)!=1:raise RuntimeError(('X-VLA native NFE/noise',self.calls,len(self.noises)))
            self.values={'pre_call0':self.nodes[0]['H']}
        finally:self.core.forward=method;torch.randn=original_randn;handle.remove()

    def selected(self):
        return [self.nodes[g] for g in (0,4,9)]

    def clean_estimate(self,node):
        # postprocess mutates grippers; clone ensures hooks never modify native tensors.
        return self.adapter.policy.action_space.postprocess(node['Y'].detach().clone())

    def native_to_physical(self,U,item):
        from ..xvla import decode_ee
        return decode_ee(U)

    def expert_native(self,item):
        from ..xvla import encode_ee
        return encode_ee(item['actions']['ee'].cuda())

    def oracle_checks(self):
        rows=[]
        space=self.adapter.policy.action_space
        for dtype in (torch.float32,torch.bfloat16):
            a=torch.randn((2,30,20),device='cuda',dtype=dtype)
            a[...,list(space.gripper_idx)]=torch.rand((2,30,2),device='cuda',dtype=dtype)*.8+.1
            y=a.clone();y[...,list(space.gripper_idx)]=torch.logit(a[...,list(space.gripper_idx)].float()).to(dtype)
            U=space.postprocess(y.clone());rel=(U.float()-a.float()).norm()/a.float().norm()
            tol=1e-5 if dtype==torch.float32 else .02
            if float(rel)>tol:raise RuntimeError('X-VLA sample and gripper oracle')
            rows.append(dict(model_id=self.mid,dtype=str(dtype),native_shape=[2,30,20],relative_L2=float(rel),
                max_abs=float((U.float()-a.float()).abs().max()),tolerance_relative_L2=tol,passed=True,
                source_file=inspect.getsourcefile(type(space)),training_target='native sample target; XYZ/rotation MSE and gripper BCEWithLogits',
                postprocess='native gripper sigmoid; native rotation projection recorded separately in physical U'))
        return rows

    def generation_contract(self):
        p=self.adapter.policy
        return dict(model_id=self.mid,native_class=type(p).__module__+'.'+type(p).__qualname__,
            actual_call_file=inspect.getsourcefile(type(self.core)),actual_call_function='Transformer.forward',
            training_source_file=inspect.getsourcefile(type(p)),training_source_function='XVLA.forward',
            scheduler='native iterative clean prediction; fixed original noise remixed with previous sample',
            prediction_type=self.prediction_type,training_path='t*noise+(1-t)*gt then native preprocess; supervise clean action',
            time_direction='noise1_to_clean0',alpha='1-t',sigma='t',alpha_dot=-1.,sigma_dot=1.,
            U_formula='native sample output followed by gripper sigmoid; physical rotation via original decoder',
            solver_consumes='raw transformer sample; remixed with fixed Q; native preprocess zeros both grippers',
            H_module='transformer.action_decoder input',H_position='transformer.norm output, action prefix, before action_decoder',
            native_horizon=30,NFE=10,H_width=1024,native_action_channels=20,effective_channels=list(range(20)),padding_channels=[],
            native_unit='xyz metres; rotation6d; gripper logits in Y and probabilities in U',
            physical_unit='xyz metres; native wxyz quaternion and gripper command',
            normalization='native ee6d action_space; no target-derived normalizer',
            source_checkpoint=str(self.adapter.init_path),code_revision='xvla_hooks',
            acceptance_status='native_capture')


class InternFlowGenerationCapture(PiGenerationCapture):
    """A1/A1.5 PI-convention action flow."""
    def __init__(self,adapter,mid):
        ActionHidden.__init__(self,adapter,mid)
        self.effective_width=14;self.prediction_type='flow_derivative'
        if mid not in (8,10):raise ValueError(mid)

    def effective(self,value):
        return value[...,self.adapter.native_indices] if self.mid==10 else value[...,:14]

    def native_to_physical(self,U,item):
        a=self.adapter;s=a.stats['action']
        return self.effective(U).float()*(s['std']+1e-6)+s['mean']+item['states']['joint'].cuda()[None,None]*a.delta_mask

    def expert_native(self,item):
        a=self.adapter;state=item['states']['joint'].cuda();s=a.stats['action']
        values=(item['actions']['joint'].cuda()-state[None]*a.delta_mask-s['mean'])/(s['std']+1e-6)
        return a.reorder(values) if self.mid==10 else torch.nn.functional.pad(values,(0,18))

    def oracle_checks(self):
        import ast,textwrap
        source=textwrap.dedent(inspect.getsource(self.core.forward));tree=ast.parse(source)
        nodes=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('x_t','u_t') for t in n.targets)]
        if len(nodes)!=2:raise RuntimeError(('native Intern interpolation AST changed',len(nodes)))
        program=compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),inspect.getsourcefile(self.core.forward),'exec')
        rows=[]
        for dtype in (torch.float32,torch.bfloat16):
            a=self.core.sample_noise((2,self.horizon,32),'cuda').to(dtype);eps=self.core.sample_noise(a.shape,'cuda').to(dtype)
            t=self.core.sample_time(2,'cuda');scope=dict(time_expanded=t[:,None,None],noise=eps,actions=a)
            exec(program,{},scope);U=scope['x_t']-t[:,None,None]*scope['u_t'];rel=(U.float()-a.float()).norm()/a.float().norm()
            tol=1e-5 if dtype==torch.float32 else .02
            if float(rel)>tol:raise RuntimeError('Intern native conversion oracle')
            rows.append(dict(model_id=self.mid,dtype=str(dtype),native_shape=list(a.shape),relative_L2=float(rel),
                max_abs=float((U.float()-a.float()).abs().max()),tolerance_relative_L2=tol,passed=True,
                actual_native_training_function=inspect.getsourcefile(self.core.forward),interpolation_source=ast.unparse(ast.Module(body=nodes,type_ignores=[]))))
        return rows

    def generation_contract(self):
        a=self.adapter;indices=a.native_indices.detach().cpu().tolist() if self.mid==10 and isinstance(a.native_indices,torch.Tensor) else list(a.native_indices) if self.mid==10 else list(range(14))
        return dict(model_id=self.mid,native_class=type(self.core).__module__+'.'+type(self.core).__qualname__,
            actual_call_file=inspect.getsourcefile(self.core.denoise_step),actual_call_function='native denoise_step',
            training_source_file=inspect.getsourcefile(self.core.forward),training_source_function='native forward',
            scheduler='unchanged original ten-step Euler',prediction_type='flow_derivative',
            training_path='x_t=t*noise+(1-t)*actions; target=noise-actions',time_direction='noise1_to_clean0',
            alpha='1-t',sigma='t',alpha_dot=-1.,sigma_dot=1.,U_formula='x_t-t*Y',
            solver_consumes='native action_out_proj derivative, original FP32 accumulator and native BF16 network input',
            H_module='action_out_proj input',H_position='native action expert final norm; state/video slots excluded',
            native_horizon=self.horizon,NFE=10,H_width=1024,native_action_channels=32,effective_channels=indices,
            padding_channels=[i for i in range(32) if i not in indices],normalization='published fixed mean/std+1e-6',
            physical_unit='joint angle plus original absolute gripper units',
            source_checkpoint=str(a.init_path),code_revision='intern_hooks',
            acceptance_status='native_capture')


class MolmoGenerationCapture(ActionHidden):
    """Molmo's forward-time noise-to-action flow, including true padding mask."""
    def __init__(self,adapter,mid):
        ActionHidden.__init__(self,adapter,mid)
        self.effective_width=14;self.prediction_type='forward_time_flow_derivative'

    @contextmanager
    def capture(self):
        self.calls=0;self.nodes=[];self.noises=[];self.values={};self.live_h=None;self.times=[]
        expert=self.core;model=self.adapter.policy.model
        method=expert.forward_with_context;schedule=expert.get_or_prepare_modulation_cache
        sig=inspect.signature(method);schedule_sig=inspect.signature(schedule)
        handles=[];patches=[]
        def patch(obj,name,value):patches.append((obj,name,getattr(obj,name)));setattr(obj,name,value)
        def head(module,args):self.live_h=self.select(args[0]).detach().clone()
        handles.append(self.head.register_forward_pre_hook(head))
        def clock(*args,**kwargs):
            bound=schedule_sig.bind_partial(*args,**kwargs).arguments
            self.times=[v.detach().clone() for v in bound['timesteps']]
            return schedule(*args,**kwargs)
        def call(*args,**kwargs):
            bound=sig.bind_partial(*args,**kwargs).arguments;x=bound['actions'].detach().clone()
            y=method(*args,**kwargs)
            self.nodes.append(dict(g=self.calls,t=self.times[self.calls],x=x,H=self.live_h,Y=y.detach().clone(),
                Y_solver=y.detach().clone().masked_fill(self.adapter.dim_padding(len(y))[:,None,:],0)))
            self.calls+=1;return y
        original_randn=torch.randn
        def draw(*args,**kwargs):
            v=original_randn(*args,**kwargs)
            if v.ndim==3 and v.shape[-2:]==(self.horizon,self.adapter.native_action_width):self.noises.append(v.detach().clone())
            return v
        patch(expert,'get_or_prepare_modulation_cache',clock);patch(expert,'forward_with_context',call);patch(torch,'randn',draw)
        try:
            yield self
            if self.calls!=10 or len(self.noises)!=1:raise RuntimeError(('Molmo actual native calls/noise',self.calls,len(self.noises)))
        finally:
            for obj,name,original in reversed(patches):setattr(obj,name,original)
            for h in handles:h.remove()

    def selected(self):return [self.nodes[g] for g in (0,4,9)]

    def clean_estimate(self,node):
        s=node['t'].float().reshape(-1)[0]
        return node['x']+(1-s)*node['Y_solver']

    def native_to_physical(self,U,item):return self.adapter.decode(U[...,:14])

    def expert_native(self,item):
        value=self.adapter.normalize(item['actions']['joint'].cuda(),'action')
        return torch.nn.functional.pad(value,(0,self.adapter.native_action_width-14))

    def oracle_checks(self):
        import ast,textwrap
        tree=ast.parse(textwrap.dedent(inspect.getsource(self.adapter.loss)))
        nodes=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('xt','target') for t in n.targets)]
        if len(nodes)!=2:raise RuntimeError('Molmo training interpolation contract changed')
        program=compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),inspect.getsourcefile(self.adapter.loss),'exec')
        rows=[]
        for dtype in (torch.float32,torch.bfloat16):
            shape=(2,self.horizon,self.adapter.native_action_width);valid=(~self.adapter.dim_padding(2))[:,None,:]
            a=torch.randn(shape,device='cuda',dtype=dtype).masked_fill(~valid,0);eps=torch.randn_like(a).masked_fill(~valid,0)
            distribution=torch.distributions.Beta(torch.tensor(1.,device='cuda'),torch.tensor(1.5,device='cuda'))
            s=.001+.999*distribution.sample((2,));scope=dict(actions=a,noise=eps,valid=valid,timesteps=s)
            exec(program,{},scope);U=scope['xt']+(1-s[:,None,None])*scope['target']
            rel=(U.float()-a.float()).norm()/a.float().norm();tol=1e-5 if dtype==torch.float32 else .02
            if float(rel)>tol:raise RuntimeError('Molmo forward-time native oracle')
            rows.append(dict(model_id=self.mid,dtype=str(dtype),native_shape=list(shape),relative_L2=float(rel),max_abs=float((U.float()-a.float()).abs().max()),
                tolerance_relative_L2=tol,passed=True,actual_native_training_function=inspect.getsourcefile(self.adapter.loss),
                interpolation_source=ast.unparse(ast.Module(body=nodes,type_ignores=[]))))
        return rows

    def generation_contract(self):
        return dict(model_id=self.mid,native_class=type(self.core).__module__+'.'+type(self.core).__qualname__,
            actual_call_file=inspect.getsourcefile(self.core.forward_with_context),actual_call_function='ActionExpert.forward_with_context',
            training_source_file=inspect.getsourcefile(self.adapter.loss),training_source_function='accepted native Molmo loss',
            scheduler='native Euler, s=idx/steps; dt=+1/steps; mask padding after derivative and state update',
            prediction_type=self.prediction_type,training_path='x=(1-s)*noise+s*action; target=action-noise',
            time_direction='noise0_to_clean1',alpha='s',sigma='1-s',alpha_dot=1.,sigma_dot=-1.,
            U_formula='x+(1-s)*Y_solver',solver_consumes='native raw derivative with real action_dim_is_pad mask',
            native_horizon=self.horizon,NFE=10,H_width=768,native_action_channels=self.adapter.native_action_width,
            effective_channels=list(range(14)),padding_channels=list(range(14,self.adapter.native_action_width)),
            H_module='action_expert.final_layer.linear input',H_position='original final modulation retained',
            normalization='published fixed q01/q99, absolute joint action',physical_unit='native absolute joints and grippers',
            source_checkpoint=str(self.adapter.init_path),code_revision='molmo_hooks',
            acceptance_status='native_capture')


class GrootGenerationCapture(ActionHidden):
    """Native N1.7 action encoder input and decoded flow velocity, same DiT call."""
    def __init__(self,adapter,mid):
        ActionHidden.__init__(self,adapter,mid)
        self.effective_width=14;self.prediction_type='forward_time_flow_derivative'

    @contextmanager
    def capture(self):
        self.calls=0;self.nodes=[];self.noises=[];self.values={};self.live_h=None;self.live_x=None;self.live_t=None
        action=self.adapter.policy.action_head;handles=[]
        def encoder(module,args):
            self.live_x=args[0].detach().clone();self.live_t=args[1].detach().float().clone()/action.num_timestep_buckets
            if not self.noises:self.noises=[self.live_x.clone()]
        def head(module,args):self.live_h=self.select(args[0]).detach().clone()
        def decoder(module,args,output):
            self.nodes.append(dict(g=self.calls,t=self.live_t,x=self.live_x,H=self.live_h,Y=output[:,-self.horizon:].detach().clone()))
            self.calls+=1
        handles.append(action.action_encoder.register_forward_pre_hook(encoder))
        handles.append(self.head.register_forward_pre_hook(head))
        handles.append(action.action_decoder.register_forward_hook(decoder))
        try:
            yield self
            if self.calls!=action.num_inference_timesteps:raise RuntimeError('GR00T native call clock')
        finally:
            for h in handles:h.remove()

    def selected(self):return [self.nodes[g] for g in sorted({0,(self.calls-1)//2,self.calls-1})]

    def clean_estimate(self,node):return node['x']+(1-node['t'].reshape(-1)[0])*node['Y']

    def native_to_physical(self,U,item):return self.adapter.decode(U,item['states']['joint'].cuda()[None])

    def expert_native(self,item):
        state=item['states']['joint'].cuda()
        return self.adapter.normalize(item['actions']['joint'][:16].cuda().double()-state[None].double(),'relative_action').float()

    def oracle_checks(self):
        import ast,textwrap
        action=self.adapter.policy.action_head;tree=ast.parse(textwrap.dedent(inspect.getsource(action.forward)))
        nodes=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('noisy_trajectory','velocity') for t in n.targets)]
        if len(nodes)!=2:raise RuntimeError('GR00T native training target source changed')
        program=compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),inspect.getsourcefile(action.forward),'exec');rows=[]
        for dtype in (torch.float32,torch.bfloat16):
            a=torch.randn((2,self.horizon,action.action_dim),device='cuda',dtype=dtype);eps=torch.randn_like(a)
            t=action.sample_time(2,device=a.device,dtype=dtype)[:,None,None];scope=dict(actions=a,noise=eps,t=t)
            exec(program,{},scope);U=scope['noisy_trajectory']+(1-t)*scope['velocity']
            rel=(U.float()-a.float()).norm()/a.float().norm();tol=1e-5 if dtype==torch.float32 else .02
            if float(rel)>tol:raise RuntimeError('GR00T native oracle failed')
            rows.append(dict(model_id=self.mid,dtype=str(dtype),native_shape=list(a.shape),relative_L2=float(rel),
                max_abs=float((U.float()-a.float()).abs().max()),tolerance_relative_L2=tol,passed=True,
                actual_native_training_function=inspect.getsourcefile(action.forward),interpolation_source=ast.unparse(ast.Module(body=nodes,type_ignores=[]))))
        return rows

    def generation_contract(self):
        action=self.adapter.policy.action_head
        return dict(model_id=self.mid,native_class=type(action).__module__+'.'+type(action).__qualname__,
            actual_call_file=inspect.getsourcefile(action.get_action_with_features),actual_call_function='get_action_with_features',
            training_source_file=inspect.getsourcefile(action.forward),training_source_function='native action head forward',
            scheduler='native Euler, continuous s=i/N; network bucket=floor(s*num_timestep_buckets)',
            prediction_type=self.prediction_type,training_path='x=(1-s)*noise+s*action; target=action-noise',
            time_direction='noise0_to_clean1',alpha='s',sigma='1-s',alpha_dot=1.,sigma_dot=-1.,
            U_formula='x+(1-s)*Y_decoded_velocity',solver_consumes='native embodiment-conditioned action_decoder velocity, no RTC input',
            native_horizon=self.horizon,NFE=action.num_inference_timesteps,H_width=1536,native_action_channels=action.action_dim,
            effective_channels=list(range(14)),padding_channels=list(range(14,action.action_dim)),
            H_module='action_head.model.proj_out_2 input',H_position='native DiT final norm and time conditioning retained',
            normalization='published fixed bounds, relative action to observed state; native clip applied in physical decoding',
            source_checkpoint=str(self.adapter.init_path),code_revision='groot17_hooks',
            acceptance_status='native_capture')


def encode_processor_expert(adapter,item,horizon):
    """Only the original action/state transforms, normalizer and channel merger."""
    p=adapter.processor;state=item['states']['joint'].cuda();action=item['actions']['joint'][:horizon].cuda()
    data=dict(state={},action={},state_is_pad=torch.zeros(1,device='cuda',dtype=torch.bool),
              action_is_pad=torch.zeros(horizon,device='cuda',dtype=torch.bool))
    native_grouped_intervals={'left_arm':(0,6),'left_gripper':(6,7),'right_arm':(7,13),'right_gripper':(13,14)}
    for meta in p.shape_meta['state']:
        start,end=meta['slice'] if 'slice' in meta else native_grouped_intervals[meta['key']]
        data['state'][meta['key']]=state[start:end][None]
    for meta in p.shape_meta['action']:
        start,end=meta['slice'] if 'slice' in meta else native_grouped_intervals[meta['key']]
        data['action'][meta['key']]=action[:,start:end]
    data=p.action_state_transform(data);data=p.normalizer.forward(data);data=p.action_state_merger.forward(data)
    return data['action'].cuda()


class G0GenerationCapture(ActionHidden):
    def __init__(self,adapter,mid):
        ActionHidden.__init__(self,adapter,mid)
        self.effective_width=14;self.prediction_type='forward_time_flow_derivative_sigma_min'

    @contextmanager
    def capture(self):
        self.calls=0;self.nodes=[];self.noises=[];self.values={};self.live_h=None;self.live_x=None;self.live_t=None
        handles=[]
        def clock(module,args):self.live_t=args[0].detach().clone()
        def encoder(module,args):
            self.live_x=args[0].detach().clone()
            if not self.noises:self.noises=[self.live_x.clone()]
        def head(module,args):self.live_h=self.select(args[0]).detach().clone()
        def decoder(module,args,output):
            self.nodes.append(dict(g=self.calls,t=self.live_t,x=self.live_x,H=self.live_h,Y=output.detach().clone()))
            self.calls+=1
        handles.append(self.core.time_embedding.register_forward_pre_hook(clock))
        handles.append(self.core.action_encoder.register_forward_pre_hook(encoder))
        handles.append(self.head.register_forward_pre_hook(head));handles.append(self.head.register_forward_hook(decoder))
        try:
            yield self
            if self.calls!=self.core.num_inference_steps:raise RuntimeError('G0 native generation count')
        finally:
            for h in handles:h.remove()

    def selected(self):return [self.nodes[g] for g in sorted({0,(self.calls-1)//2,self.calls-1})]

    def clean_estimate(self,node):
        c=1-self.core.flow_sig_min;t=node['t'].reshape(-1)[0]
        return c*node['x']+(1-c*t)*node['Y']

    def native_to_physical(self,U,item):return self.adapter.physical(U,self.adapter._generation_last_batch['proprio'])

    def expert_native(self,item):return encode_processor_expert(self.adapter,item,self.horizon)

    def oracle_checks(self):
        rows=[];model=self.core
        for dtype in (torch.float32,torch.bfloat16):
            a=torch.randn((2,self.horizon,model.action_dim),device='cuda',dtype=dtype);eps=torch.randn_like(a);t=torch.rand((2,),device='cuda',dtype=dtype)
            x=model.psi_t(eps,a,t);y=a-(1-model.flow_sig_min)*eps
            U=(1-model.flow_sig_min)*x+(1-(1-model.flow_sig_min)*t[:,None,None])*y
            rel=(U.float()-a.float()).norm()/a.float().norm();tol=1e-5 if dtype==torch.float32 else .025
            if float(rel)>tol:raise RuntimeError('G0 native sigma_min oracle')
            rows.append(dict(model_id=self.mid,dtype=str(dtype),native_shape=list(a.shape),relative_L2=float(rel),max_abs=float((U.float()-a.float()).abs().max()),
                tolerance_relative_L2=tol,passed=True,actual_native_training_function=inspect.getsourcefile(model.psi_t),
                interpolation_source=inspect.getsource(model.psi_t),flow_sig_min=float(model.flow_sig_min)))
        return rows

    def generation_contract(self):
        c=1-float(self.core.flow_sig_min)
        return dict(model_id=self.mid,native_class=type(self.core).__module__+'.'+type(self.core).__qualname__,
            actual_call_file=inspect.getsourcefile(self.core.infer_action),actual_call_function='infer_action',
            training_source_file=inspect.getsourcefile(self.core.psi_t),training_source_function='psi_t and native forward velocity',
            scheduler='native in-place Euler with ascending BF16 t; original final clip',prediction_type=self.prediction_type,
            training_path=f'x=(1-{c}*t)*noise+t*actions; target=actions-{c}*noise',time_direction='noise0_to_clean1',
            alpha='t',sigma=f'1-{c}*t',alpha_dot=1.,sigma_dot=-c,U_formula=f'{c}*x+(1-{c}*t)*Y',
            native_horizon=self.horizon,NFE=self.core.num_inference_steps,H_width=1024,native_action_channels=self.core.action_dim,
            effective_channels=list(range(14)),padding_channels=list(range(14,self.core.action_dim)),
            H_module='joint_model action residual into action_decoder',H_position='native action residual, unchanged normalization',
            source_checkpoint=str(self.adapter.init_path),normalization='original fixed processor action-state transforms and normalizer',
            solver_consumes='native action_decoder velocity',code_revision='g0_hooks',
            acceptance_status='native_capture')


def cuda_processor(adapter):
    """Independent native numeric processor; original deployment object stays intact."""
    import copy
    if hasattr(adapter,'_generation_cuda_processor'):return adapter._generation_cuda_processor
    result=copy.copy(adapter.processor)
    seen=set()
    def move(value):
        if isinstance(value,torch.Tensor):return value.detach().to('cuda')
        if isinstance(value,dict):return {k:move(v) for k,v in value.items()}
        if isinstance(value,list):return [move(v) for v in value]
        if isinstance(value,tuple):return tuple(move(v) for v in value)
        if hasattr(value,'__dict__') and id(value) not in seen:
            seen.add(id(value));new=copy.copy(value)
            for k,v in vars(value).items():
                if k in ('tokenizer','processor','image_transform','train_transforms','val_transforms'):continue
                if isinstance(v,(torch.Tensor,dict,list,tuple)) or hasattr(v,'__dict__') and type(v).__module__.startswith(('g05.','galaxea_fm.')):
                    setattr(new,k,move(v))
            return new
        return value
    for key in ('_normalizer','action_state_transforms','action_state_merger'):
        setattr(result,key,move(getattr(adapter.processor,key)))
    adapter._generation_cuda_processor=result;return result


class G05GenerationCapture(ActionHidden):
    def __init__(self,adapter,mid):
        ActionHidden.__init__(self,adapter,mid)
        self.effective_width=14;self.prediction_type='native_configured_flow_derivative'
        self.helper=self.core.fm_helper
        from ..g05 import PHYSICAL_SLOTS
        self.indices=list(PHYSICAL_SLOTS)

    @contextmanager
    def capture(self):
        self.calls=0;self.nodes=[];self.noises=[];self.values={};self.live_x=None;self.live_t=None;self.live_h=None
        expert=self.core.action_expert;handles=[];original_time=expert.encode_time;original_noise=self.helper._sample_noise
        def clock(t,*args,**kwargs):self.live_t=t.detach().clone();return original_time(t,*args,**kwargs)
        def noise(*args,**kwargs):
            value=original_noise(*args,**kwargs);self.noises.append(value.detach().clone());return value
        def encoder(module,args):self.live_x=args[0].detach().clone()
        def head(module,args):self.live_h=self.select(args[0]).detach().clone()
        def decoder(module,args,output):
            self.nodes.append(dict(g=self.calls,t=self.live_t,x=self.live_x,H=self.live_h,Y=output.detach().clone()));self.calls+=1
        expert.encode_time=clock;self.helper._sample_noise=noise
        handles.append(expert.input_proj.register_forward_pre_hook(encoder))
        handles.append(self.head.register_forward_pre_hook(head));handles.append(self.head.register_forward_hook(decoder))
        try:
            yield self
            if self.calls!=self.helper.num_inference_steps or len(self.noises)!=1:raise RuntimeError('G0.5 native NFE/noise')
        finally:
            expert.encode_time=original_time;self.helper._sample_noise=original_noise
            for h in handles:h.remove()

    def selected(self):return [self.nodes[g] for g in sorted({0,(self.calls-1)//2,self.calls-1})]
    def effective(self,value):return value[...,self.indices]
    def clean_estimate(self,node):
        t=node['t'].float().reshape(-1)[0]
        return node['x']-t*node['Y'] if self.helper.time_convention=='pi_convention' else node['x']+(1-t)*node['Y']

    def native_to_physical(self,U,item):
        from ..g05 import physical_chunk
        return physical_chunk(cuda_processor(self.adapter),U,self.adapter._generation_last_batch['proprio'].cuda()).cuda()

    def expert_native(self,item):
        from types import SimpleNamespace
        return encode_processor_expert(SimpleNamespace(processor=cuda_processor(self.adapter)),item,self.horizon)

    def oracle_checks(self):
        rows=[];helper=self.helper
        for dtype in (torch.float32,torch.bfloat16):
            a=torch.randn((2,self.horizon,helper.action_dim),device='cuda',dtype=dtype);eps=torch.randn_like(a);t=torch.rand((2,),device='cuda',dtype=dtype)
            x=helper.psi_t(eps,a,t);y=eps-a if helper.time_convention=='pi_convention' else a-eps
            zero=helper.cal_fm_loss(y,eps,a,torch.zeros((2,self.horizon),device='cuda',dtype=torch.bool))
            if float(zero)!=0:raise RuntimeError('native G0.5 derivative target mismatch')
            U=x-t[:,None,None]*y if helper.time_convention=='pi_convention' else x+(1-t[:,None,None])*y
            rel=(U.float()-a.float()).norm()/a.float().norm();tol=1e-5 if dtype==torch.float32 else .025
            if float(rel)>tol:raise RuntimeError('G0.5 native conversion oracle')
            rows.append(dict(model_id=self.mid,dtype=str(dtype),native_shape=list(a.shape),relative_L2=float(rel),max_abs=float((U.float()-a.float()).abs().max()),
                tolerance_relative_L2=tol,passed=True,native_target_loss=float(zero),time_convention=helper.time_convention,
                actual_native_training_function=inspect.getsourcefile(helper.psi_t),interpolation_source=inspect.getsource(helper.psi_t)))
        return rows

    def generation_contract(self):
        h=self.helper;pi=h.time_convention=='pi_convention'
        return dict(model_id=self.mid,native_class=type(h).__module__+'.'+type(h).__qualname__,
            actual_call_file=inspect.getsourcefile(h.infer),actual_call_function='FMHelper.infer',
            training_source_file=inspect.getsourcefile(h.psi_t),training_source_function='psi_t, cal_fm_loss',
            scheduler='native Euler and configured correlation/padding, original full NFE',prediction_type=self.prediction_type,
            training_path='(1-t)*actions+t*noise; target=noise-actions' if pi else '(1-t)*noise+t*actions; target=actions-noise',
            time_direction=h.time_convention,alpha='1-t' if pi else 't',sigma='t' if pi else '1-t',
            alpha_dot=-1. if pi else 1.,sigma_dot=1. if pi else -1.,U_formula='x-t*Y' if pi else 'x+(1-t)*Y',
            native_horizon=self.horizon,NFE=h.num_inference_steps,H_width=1024,native_action_channels=h.action_dim,
            effective_channels=self.indices,padding_channels=[i for i in range(h.action_dim) if i not in self.indices],
            H_module='action_expert.output_proj input',H_position='original action_hidden before native decode/output_proj',
            source_checkpoint=str(self.adapter.init_path),normalization='original target grouped processor and fixed statistics; GPU copy for appended U',
            solver_consumes='native FM velocity with original pad mask',code_revision='g05_hooks',
            acceptance_status='native_capture')
