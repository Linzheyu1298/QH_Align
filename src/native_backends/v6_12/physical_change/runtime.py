"""Read-only native model factories."""
import torch
from functools import wraps
from . import ROOT

def native_arithmetic(method):
    @wraps(method)
    def call(self,*args,**kwargs):
        old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        flags=getattr(self,'native_math_flags',old)
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=flags
        try:return method(self,*args,**kwargs)
        finally:torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=old
    return call

class Native:
    def __new__(cls,mid,bench):
        if mid in (16,19):
            from .custom_native import XrNative
            return XrNative(mid,bench)
        if mid in (17,18):
            from .custom_native import DmNative
            return DmNative(mid,bench)
        return super().__new__(cls)
    def __init__(self,mid,bench):
        from ..triangle import runtime as rt
        native_batch=rt.native_batch
        def observed(adapter,model,items):
            if model==11:
                from ..generation_target.native_capture import cuda_processor
                original=adapter.processor;adapter.processor=cuda_processor(adapter)
                try:value=native_batch(adapter,model,items)
                finally:adapter.processor=original
            else:value=native_batch(adapter,model,items)
            adapter._generation_last_batch=value;return value
        rt.native_batch=observed
        from ..common import RAM
        from ..generation_target.native_capture import PiGenerationCapture,XVLAGenerationCapture,InternFlowGenerationCapture,MolmoGenerationCapture,GrootGenerationCapture,G0GenerationCapture,G05GenerationCapture
        from ..generation_target.native_dm import DM0GenerationCapture
        from ..generation_target.native_go1 import GO1GenerationCapture
        from ..generation_target.native_jax import JaxGenerationCapture
        factory={1:PiGenerationCapture,2:XVLAGenerationCapture,3:MolmoGenerationCapture,4:PiGenerationCapture,5:GrootGenerationCapture,
            8:InternFlowGenerationCapture,9:G0GenerationCapture,10:InternFlowGenerationCapture,11:G05GenerationCapture,
            12:GO1GenerationCapture,13:DM0GenerationCapture,14:JaxGenerationCapture,15:JaxGenerationCapture}
        if mid in (21,22,24,25):
            import importlib
            m=importlib.import_module('native_backends.v6_12.generation_target.'+{21:'evo',22:'rdt',24:'hrdt',25:'groot16'}[mid])
            self.adapter=m.Branch(bench);self.reader=self.adapter.reader;self.hidden=m.Capture(self.adapter,mid)
        elif bench=='robocasa365' and mid in (1,4):
            from ..generation_target.rc365 import PiBranch,PrefixReadout,Capture
            self.adapter=PiBranch(mid);self.reader=PrefixReadout(self.adapter);self.hidden=Capture(self.adapter,mid)
        else:
            self.adapter=rt.branch(mid,'base',RAM/'flat_lr_metadata'/f'm{mid:02d}',fixed_inference=True)
            self.reader=rt.tap(self.adapter,mid);self.hidden=factory[mid](self.adapter,mid)
            if mid in (14,15):self.reader=self.hidden.reader
        self.mid=mid;self.bench=bench;self.adapter.model_id=mid
        self.contract=self.hidden.generation_contract();self.contract['benchmark']=bench
        self.mode=self.adapter.action_mode
        self.init_scope=self.adapter.initialization.get('init_scope',
            'robot_pretrained_backbone/native_seed2026_FiLM_head_proprio_and_LoRA' if mid==7 else 'native_base_initialization')
        self.checkpoint=str(self.adapter.init_path)
        self.native_math_flags=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        self.contract.update(native_matmul_TF32=self.native_math_flags[0],native_cudnn_TF32=self.native_math_flags[1],geometry_TF32=False)
        self.contract.update(init_scope=self.init_scope,action_mode=self.mode)
    @native_arithmetic
    def run(self,item,seed,capture=True):
        from ..triangle.runtime import predict_captured
        item['metadata']['evaluation_seed']=seed
        if capture:
            with self.hidden.capture():R,features=predict_captured(self.adapter,self.mid,self.reader,[item])
        else:R,features=predict_captured(self.adapter,self.mid,self.reader,[item])
        z={mask:v[0].detach().float() for (name,mask),v in features.items() if name==getattr(self.adapter,'alignment_readout','P3-VT')}
        if not capture:return R,z,[],[]
        nodes=[]
        for n in self.hidden.selected():
            U=self.hidden.clean_estimate(n)
            nodes.append(dict(g=n['g'],t=n['t'],H=n['H'].detach().float(),
                U=self.hidden.native_to_physical(U,item).detach().float(),U_native=U.detach().float(),
                Y=n['Y'].detach().float(),x=n['x'].detach().float() if n['x'] is not None else None))
        return R,z,nodes,[v.detach().clone() for v in self.hidden.noises]
