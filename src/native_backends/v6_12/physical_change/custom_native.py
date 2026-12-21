"""Original XR/DM forward entry points without training-only distributed state."""
from contextlib import contextmanager
import torch
from ..supplement.readout import pool
from .runtime import native_arithmetic

class DmNative:
    def __init__(self,mid,bench):
        from ..generation_target import dm05
        self.module=dm05;self.mid=mid;self.bench=bench
        self.model,self.stats,self.identity=dm05.load(mid);self.model.eval()
        self.processor=dm05.processor(mid);self.capture=dm05.Capture(self.model)
        self.execution=dm05.Dispatch(self.model).eval()
        self.mode='joint';self.checkpoint=self.identity['source_checkpoint'];self.init_scope=self.identity['init_scope']
        self.contract=dict(self.identity,benchmark=bench,prediction_type='reverse_time_flow_derivative',
            native_action_channels=32,effective_channels=list(range(14)),padding_channels=list(range(14,32)),
            H_module='_action_output_proj input',H_position='actual final adaptive RMS norm; original full action suffix',
            U_formula='x-t*Y',NFE=10,execution_scope='native inference only; original precision policy; zero optimizer updates; no distributed training wrapper')
        self.adapter=self
        self.native_math_flags=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        # Use the eager Euler branch so Python readout hooks observe each step (CUDA-graph replay skips them).
        self._native_graph_gate=self.model._can_use_suffix_graph
        self.model._can_use_suffix_graph=lambda *a,**kw:False
        self.contract.update(native_solver_execution='original complete eager10-step branch; optional cached graph replay disabled to expose every native readout',
            solver_steps_changed=False,network_dtype_changed=False)
    @property
    def policy(self):return self.model
    def reset(self):raise RuntimeError('fixed pretrained parameters')
    @contextmanager
    def prefix_only(self):
        orig=self.model._compute_prefix_cache
        def run(**kw):
            out=orig(**kw);self.capture.Z=out[1].detach().clone();return out
        self.model._compute_prefix_cache=run
        try:yield
        finally:self.model._compute_prefix_cache=orig
    @native_arithmetic
    def run(self,item,seed,capture=True):
        batch=self.module.make_batch(item,self.processor,self.stats,self.mid,False)
        with torch.random.fork_rng(devices=[0]),torch.no_grad():
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            with self.capture.capture() if capture else self.prefix_only():native=self.execution(batch,False)
        R=self.module.physical(native,self.stats);Z=self.capture.pooled(batch,item,self.processor)
        if not capture:return R,Z,[],[]
        nodes=[]
        for g in (0,4,9):
            n=self.capture.nodes[g];t=n['t'].float().reshape(-1)[0];U=n['x'].float()-t*n['Y'].float()
            nodes.append(dict(g=g,t=n['t'],H=n['H'].float(),U=self.module.physical(U,self.stats),
                              U_native=U,Y=n['Y'].float(),x=n['x'].float()))
        return R,Z,nodes,[v.clone() for v in self.capture.noises]

class XrNative:
    def __init__(self,mid,bench):
        from ..generation_target import xr1,xr0,xr1_rc
        self.module=xr0 if mid==19 else xr1_rc if bench=='robocasa365' else xr1
        self.mid=mid;self.bench=bench;self.model,self.stats,self.identity=self.module.load()
        # The accepted training wrapper executes BF16 operands after FP32
        # sharding. Fixed inference retains those same BF16 network operands.
        self.model.bfloat16().eval();self.processor=self.module.processor();self.capture=self.module.Capture(self.model)
        self.mode=getattr(self.module,'ACTION_MODE','ee');self.checkpoint=str(self.module.WEIGHTS)
        self.init_scope='released_robot_pretrained_base'
        self.contract=dict(self.identity,benchmark=bench,model_id=mid,native_action_channels=32 if mid==19 else 60,
            native_horizon=16 if bench=='robocasa365' else 30,effective_channels=self.module.EFFECTIVE,
            H_width=1024,H_width_source='XR1 native Projector(1024,...) or XR0 frozen dit_config.hidden_size=1024; actual tap width checked below',
            H_module='action_output_layer input',H_position='original DiT residual after native time conditioning',
            U_formula='x+(1-t)*Y',prediction_type='forward_time_flow_derivative',
            execution_scope='original fixed BF16 inference; no optimizer or distributed training wrapper')
        self.adapter=self
        self.native_math_flags=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    @property
    def policy(self):return self.model
    def reset(self):raise RuntimeError('fixed pretrained parameters; no optimizer reset')
    @contextmanager
    def prefix_only(self):
        def run(module,args,value):self.capture.Z=value.detach().clone()
        h=self.model.vlm.model.language_model.norm.register_forward_hook(run)
        try:yield
        finally:h.remove()
    def pooled(self,batch,item):
        ids=batch['input_ids'];mask=batch['attention_mask'].bool();image=ids==151655
        rendered=self.processor.tokenizer.decode(ids[0],skip_special_tokens=False)
        encoded=self.processor.tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
        if encoded['input_ids']!=ids[0].tolist():raise RuntimeError('XR task offset/token identity')
        text=item['metadata']['instruction']
        task=text.strip().rstrip('.')+'.' if self.bench!='robocasa365' else text
        start=rendered.find(task)
        if start<0:raise RuntimeError('XR exact native instruction span missing')
        taskmask=torch.tensor([[z>start and a<start+len(task) and z>a for a,z in encoded['offset_mapping']]],device='cuda')&mask
        return dict(native_prefix=pool(self.capture.Z,mask)[0],image_task_span=pool(self.capture.Z,image|taskmask)[0])
    @native_arithmetic
    def run(self,item,seed,capture=True):
        batch=self.module.make_batch(item,self.processor,self.stats,'cuda:0')
        with torch.random.fork_rng(devices=[0]),torch.no_grad():
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            with self.capture.capture() if capture else self.prefix_only():native=self.model(dict(batch),return_loss=False)
        R=self.module.physical(native,item,self.stats);Z=self.pooled(batch,item)
        if not capture:return R,Z,[],[]
        nodes=[]
        if len(self.capture.nodes)!=5:raise RuntimeError('XR native full5 NFE')
        for g in (0,2,4):
            n=self.capture.nodes[g];t=n['t'].float();U=n['x'].float()+(1-t)*n['Y'].float()
            if n['H'].shape[-1]!=self.contract['H_width']:raise RuntimeError('XR actual H tap width differs from frozen constructor')
            nodes.append(dict(g=g,t=n['t'],H=n['H'].float(),U=self.module.physical(U,item,self.stats),
                              U_native=U,Y=n['Y'].float(),x=n['x'].float()))
        return R,Z,nodes,[self.capture.nodes[0]['x'].clone()]
