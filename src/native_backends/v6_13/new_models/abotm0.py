from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""ABot-M0 original action-pretrained architecture; no optional VGGT tensors."""
import importlib.machinery
import json
from pathlib import Path
import sys
import types
import torch
CACHE=Path(str(_assets/'paired'))
CODE=CACHE/'code/abotm0';BASE=CACHE/'models/abotm0';RECIPE=CACHE/'models/abotm0_recipe';PROCESSOR=CACHE/'models/abot_vlm_processor'

def imports():
    sys.path[:0]=[str(CACHE/'runtime/newfamily_deps'),str(_assets/'shared/assets/runtime/groot17_deps'),str(CACHE/'runtime/lingbot_deps'),str(_assets/'generation/runtime/xr1_deps'),str(CODE)]
    for name in ('ABot','ABot.model','ABot.model.modules','ABot.model.modules.vlm','ABot.model.modules.action_model','ABot.model.modules.action_model.flow_matching_head'):
        if name not in sys.modules:
            m=types.ModuleType(name);m.__path__=[str(CODE/name.replace('.','/'))];m.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True);sys.modules[name]=m
    from ABot.model.modules.action_model.AML_ActionHeader import FlowmatchingActionHead
    from ABot.model.modules.vlm.QWen3 import _QWen3_VL_Interface
    from transformers import AutoConfig,Qwen3VLForConditionalGeneration
    from omegaconf import OmegaConf
    return FlowmatchingActionHead,_QWen3_VL_Interface,AutoConfig,Qwen3VLForConditionalGeneration,OmegaConf

class Policy(torch.nn.Module):
    def __init__(self,device='meta'):
        super().__init__()
        Head,Interface,AutoConfig,VLM,OmegaConf=imports()
        self.config=OmegaConf.load(RECIPE/'config.yaml');self.config.framework.use_vggt=False
        cfg=AutoConfig.from_pretrained(str(PROCESSOR),local_files_only=True);cfg._attn_implementation='sdpa'
        from transformers.modeling_utils import no_init_weights
        valid=torch.distributions.Distribution._validate_args
        if device=='meta':torch.distributions.Distribution.set_default_validate_args(False)
        try:
            with torch.device(device),no_init_weights():
                wrapper=Interface.__new__(Interface);torch.nn.Module.__init__(wrapper)
                wrapper.model=VLM(cfg);wrapper.config=self.config;wrapper.model.config.hidden_size=cfg.text_config.hidden_size
                self.qwen_vl_interface=wrapper
                self.action_model=Head(self.config)
        finally:torch.distributions.Distribution.set_default_validate_args(valid)
        self.use_vggt=False
    def sample_actions(self,batch,state):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            output=self.qwen_vl_interface(**batch,output_attentions=False,output_hidden_states=True,return_dict=True)
        # Native AML head returns clean samples, before Euler velocity conversion.
        dtype=next(self.action_model.parameters()).dtype
        hidden=output.hidden_states[-1].to(dtype=dtype)
        if state is not None:state=state.to(dtype=dtype)
        return self.action_model.predict_action(hidden,state)

from contextlib import contextmanager
class Capture:
    def __init__(self,owner):
        self.owner=owner;self.nodes=[];self.noises=[];self.horizon=16
        self.layers=owner.policy.action_model.model.transformer_blocks
    def select(self,value):return value[:,-16:]
    def select_depth(self,value):return self.select(value)
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.x=None;self.t=None;self.H=None
        head=self.owner.policy.action_model;randn=torch.randn
        def draw(*a,**kw):
            value=randn(*a,**kw);self.noises.append(value.detach().clone());return value
        def encode(module,args):self.x=args[0].detach().clone();self.t=args[1].detach().clone()
        def before(module,args):self.H=self.select(args[0]).detach().clone()
        def after(module,args,value):self.nodes.append(dict(g=len(self.nodes),x=self.x,t=self.t,H=self.H,Y=self.select(value).detach().clone()))
        hooks=[head.action_encoder.register_forward_pre_hook(encode),head.model.proj_out_2.register_forward_pre_hook(before),head.action_decoder.register_forward_hook(after)]
        torch.randn=draw
        try:yield self
        finally:
            torch.randn=randn
            for h in hooks:h.remove()
    def clean_estimate(self,node):return node['Y'].float()

class Native:
    def __init__(self,mid=34,bench='robotwin'):
        if mid!=34 or bench not in ('robotwin','robodojo'):raise ValueError('ABot-M0 original base with published visual/language Dojo/Twin profile required')
        from ..core import bootstrap
        bootstrap();self.policy=Policy('cuda')
        # Native Qwen loader uses BF16, native AML head constructor FP32.
        for parameter in self.policy.qwen_vl_interface.model.parameters():
            if parameter.is_floating_point():parameter.data=parameter.data.to(dtype=torch.bfloat16)
        path=BASE/'ABot_M0_Pretrain.pt'
        state=torch.load(path,map_location='cpu',weights_only=True,mmap=False)
        if set(state)!=set(self.policy.state_dict()):raise RuntimeError('ABot-M0 original962-tensor key identity')
        self.policy.load_state_dict(state,strict=True);del state
        self.policy.eval().requires_grad_(False)
        from transformers import AutoProcessor
        self.processor=AutoProcessor.from_pretrained(str(PROCESSOR),local_files_only=True)
        self.processor.tokenizer.padding_side='left';self.policy.qwen_vl_interface.processor=self.processor
        self.mid=mid;self.bench=bench;self.adapter=self;self.model=self.policy;self.checkpoint=str(path);self.init_path=path
        self.init_scope='action_pretrained_base: ABot-M0 pretrain (962 tensors incl. 248 AML head tensors; h16/output1024; optional VGGT absent)'
        self.contract=dict(model_id=34,benchmark=bench,base_stage='action_pretrained_base',native_horizon=16,native_action_channels=14,effective_channels=list(range(14)),padding_channels=[],H_width=768,H_module='action_model.model.proj_out_2 input',H_position='DiT final norm and time modulation, before 768-to-1024 projection and MLP decoder',NFE=4,prediction_type='clean_sample',time_direction='noise0_to_clean1',alpha='t/1000',sigma='1-t/1000',U_formula='Y',native_prediction='AML clean action sample; Euler velocity=(Y-x)/(1-t)',source_revision='c94a76bd1dec9eaaa72f8dfd503941bc0f45db25',code_revision='ee9013cd8341d5424aa722a8cf25e8985a6e673b',camera_order=['cam_head','cam_left_wrist','cam_right_wrist'],state_conditioned=False,state_omission_source='Twin interface pops state; Dojo XPolicyLab defaults include_state=False',base_head_retained=True,target_head_architecture_difference='target recipes use h50/output2560; pretrain uses h16/output1024',normalization='images and instruction inputs; normalized action head queried directly',action_order=['left_arm_joint6','right_arm_joint6','left_gripper','right_gripper'],precision='Qwen BF16 with AML head FP32 (VLM hidden cast to head dtype)',precision_revision='cast conditioning to head parameter dtype',last_native_output_identity='normalized_native_action16x14',weights_strictly_restored=True,spectral_buffers='keep constructor precision; cast Qwen parameters only; action head FP32',depth_tap='16 action DiT transformer blocks')
        self.initialization=dict(source_checkpoint=str(path),bytes=path.stat().st_size,mtime=path.stat().st_mtime,loaded_tensors=len(self.policy.state_dict()),target_weights_loaded=False,source_config=str(RECIPE/'config.yaml'),processor_source=str(PROCESSOR),optional_VGGT_parameters_absent_from_published_checkpoint=True)
        self.hidden=Capture(self);self._prepared={}
        
    def batch(self,item):
        from PIL import Image
        key=item['metadata'].get('observation_id',item['metadata'].get('source_query_id'))
        if key in self._prepared:return self._prepared[key]
        images=[]
        for cam in self.contract['camera_order']:
            value=item['decoded_images'][cam].byte().cpu().permute(1,2,0).contiguous()
            images.append(Image.fromarray(value.numpy()).resize((224,224)))
        out=self.policy.qwen_vl_interface.build_qwenvl_inputs([images],[item['metadata']['instruction']])
        self._prepared={key:out};return out
    def run(self,item,seed,capture=True):
        self.last_native_output=None;batch=self.batch(item)
        torch.manual_seed(int(seed));torch.cuda.manual_seed(int(seed))
        with torch.no_grad():
            if capture:
                with self.hidden.capture():out=self.policy.sample_actions(batch,None)
            else:out=self.policy.sample_actions(batch,None)
        self.last_native_output=out.detach().clone()
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)
