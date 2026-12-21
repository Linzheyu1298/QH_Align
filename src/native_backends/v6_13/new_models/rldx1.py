from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""Original RLDX-1 PT action policy with published RC365 four-frame inputs."""
from contextlib import contextmanager
import importlib.machinery
import json
import os
from pathlib import Path
import sys
import types
import torch
CACHE=Path(str(_assets/'paired'))
CODE=CACHE/'code/rldx1';BASE=CACHE/'models/rldx1';RECIPE=CACHE/'models/rldx_rc365_recipe';PROCESSOR=CACHE/'models/rldx_vlm_processor'

def imports():
    os.environ['RLDX_ATTN_IMPL']='sdpa';os.environ['NO_ALBUMENTATIONS_UPDATE']='1'
    sys.path[:0]=[str(_assets/'shared/assets/runtime/groot17_deps'),str(CACHE/'runtime/lingbot_deps'),str(_assets/'generation/runtime/xr1_deps'),str(CODE)]
    import transformers.utils.generic as generic
    original=generic.check_model_inputs
    def compatible(value=True):
        # Adapt pre-factory decorator spelling to Transformers 4.57.
        return original()(value) if callable(value) else original(value)
    generic.check_model_inputs=compatible
    try:
        from rldx.configs.model.rldx import RLDXConfig
        from rldx.model.core.rldx import RLDX
        from rldx.model.core.processing_rldx import RLDXProcessor
    finally:generic.check_model_inputs=original
    return RLDXConfig,RLDX,RLDXProcessor

def build(device='meta'):
    Config,Policy,Processor=imports()
    cfg=Config.from_pretrained(str(BASE));cfg.model_name=str(PROCESSOR)
    from transformers.modeling_utils import no_init_weights
    valid=torch.distributions.Distribution._validate_args
    if device=='meta':torch.distributions.Distribution.set_default_validate_args(False)
    try:
        with torch.device(device),no_init_weights():
            policy=Policy(cfg,transformers_loading_kwargs={'skip_pretrained_weights':True,'local_files_only':True,'trust_remote_code':True})
    finally:torch.distributions.Distribution.set_default_validate_args(valid)
    return policy,Processor

class Capture:
    def __init__(self,owner):
        self.owner=owner;self.nodes=[];self.noises=[];self.horizon=16
        m=owner.policy.action_model.model
        self.layers=torch.nn.ModuleList([*m.double_blocks,*m.single_blocks])
    def select(self,value):return value[:,-16:]
    def select_depth(self,value):
        # Double-stream blocks return (actual state/action stream, language);
        # single-stream blocks return VL|time|state|action, action is suffix.
        return self.select(value[0] if isinstance(value,tuple) else value)
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.x=None;self.t=None;self.H=None
        head=self.owner.policy.action_model;randn=torch.randn
        def draw(*a,**kw):
            value=randn(*a,**kw)
            self.noises.append(value.detach().clone())
            return value
        def before_encoder(module,args):
            self.x=args[0].detach().clone();self.t=args[1].detach().clone()
        def before_output(module,args):self.H=self.select(args[0]).detach().clone()
        def after_decoder(module,args,value):
            self.nodes.append(dict(g=len(self.nodes),x=self.x,t=self.t,H=self.H,Y=self.select(value).detach().clone()))
        hooks=[head.action_encoder.register_forward_pre_hook(before_encoder),head.model.proj_out_2.register_forward_pre_hook(before_output),head.action_decoder.register_forward_hook(after_decoder)]
        torch.randn=draw
        try:yield self
        finally:
            torch.randn=randn
            for h in hooks:h.remove()
    def clean_estimate(self,node):return node['x'].float()+(1-node['t'].float().reshape(-1)[0])*node['Y'].float()

class Native:
    def __init__(self,mid=30,bench='robocasa365'):
        if mid!=30 or bench!='robocasa365':raise ValueError('RLDX original PT with published RC365 profile required')
        from ..core import bootstrap
        bootstrap();self.policy,Processor=build('cuda')
        from safetensors.torch import load_file
        expected=set(self.policy.state_dict());loaded=set();files=[]
        for path in sorted(BASE.glob('model-*-of-*.safetensors')):
            state=load_file(str(path),device='cuda',backend='pread')
            if loaded.intersection(state) or set(state)-expected:raise RuntimeError('RLDX base tensor identity')
            result=self.policy.load_state_dict(state,strict=False)
            if result.unexpected_keys:raise RuntimeError('RLDX unrecognized tensor')
            loaded.update(state);files.append(dict(path=str(path),bytes=path.stat().st_size,mtime=path.stat().st_mtime));del state
        if loaded!=expected:raise RuntimeError(('RLDX missing original tensors',sorted(expected-loaded)))
        # Preserve original complex64 RoPE spectral buffers: Module.to(BF16)
        # would discard their imaginary components. Cast only real parameters.
        for parameter in self.policy.parameters():
            if parameter.is_floating_point():parameter.data=parameter.data.to(dtype=torch.bfloat16)
        self.policy.eval().requires_grad_(False)
        cfg=json.loads((RECIPE/'processor_config.json').read_text())['processor_kwargs']
        cfg['model_name']=str(PROCESSOR)
        # Original processor owns only images/text here; fixed state statistics
        # are ported separately to Torch CUDA, preserving its FP64 bounds.
        self.processor=Processor(**cfg,statistics=None,transformers_loading_kwargs={'local_files_only':True,'trust_remote_code':True,'use_fast':True});self.processor.eval()
        self.modality=cfg['modality_configs']['general_embodiment']
        stats=json.loads((RECIPE/'statistics.json').read_text())['general_embodiment']['state']
        keys=self.modality['state']['modality_keys']
        self.low=torch.cat([torch.tensor(stats[k]['q01'],device='cuda',dtype=torch.float64) for k in keys]);self.high=torch.cat([torch.tensor(stats[k]['q99'],device='cuda',dtype=torch.float64) for k in keys])
        if self.low.numel()!=16 or self.modality['video']['delta_indices']!=[-6,-4,-2,0]:raise RuntimeError('RLDX RC365 source profile identity')
        self.mid=mid;self.bench=bench;self.adapter=self;self.model=self.policy;self.init_path=BASE;self.checkpoint=str(BASE)
        self.init_scope='action_pretrained_base: RLDX-1-PT (VTC-Qwen3-VL, cognition tokens, MSAT action decoder)'
        self.contract=dict(model_id=30,benchmark=bench,base_stage='action_pretrained_base',native_horizon=16,native_action_channels=64,effective_channels=list(range(12)),padding_channels=list(range(12,64)),H_width=1536,H_module='action_model.model.proj_out_2 input',H_position='after native final LayerNorm and timestep modulation, before1536to1024 projection',NFE=4,prediction_type='flow_derivative',time_direction='noise0_to_clean1',alpha='t',sigma='1-t',U_formula='x+(1-t)*Y',native_category_id=0,source_revision='38fb9498af6650915a79cd44cb3169026072081d',code_revision='cf67c31f7f168ebbca6d06e8c3c23914cb94435c',profile_revision='c53d0bc01f723dd536fe505d9a3dac25bacbe78a',normalization='published RC365 state16 q01/q99, clip and pad64; no target query fitting',state_order=keys,camera_order=self.modality['video']['modality_keys'],video_offsets=[-6,-4,-2,0],video_frames=4,use_memory=False,depth_tap='actual MSAT4 double-stream then8 single-stream action suffix',attention_backend='original source RLDX_ATTN_IMPL=sdpa fallback',last_native_output_identity='normalized_native_action16x64',weights_strictly_restored=True,compatibility_revision='original check_model_inputs decorator factory API bridge; real parametersBF16; original complex64 spectral buffers retained')
        self.initialization=dict(source_checkpoint=str(BASE),files=files,loaded_tensors=len(loaded),target_weights_loaded=False,normalization_source=str(RECIPE/'statistics.json'),processor_source=str(PROCESSOR),optional_duplicate_VLM_weights_downloaded=False)
        self.hidden=Capture(self);self._prepared={}
        
    def batch(self,item):
        import re
        from PIL import Image
        import torch.nn.functional as F
        key=item['metadata'].get('observation_id',item['metadata'].get('source_query_id'))
        if key in self._prepared:return self._prepared[key]
        history=item['observation_history']
        if tuple(history['offsets'])!=(-6,-4,-2,0):raise RuntimeError('RLDX requires four real recorded frames')
        images={}
        for dst,src in zip(self.modality['video']['modality_keys'],('base_0_rgb','right_wrist_0_rgb','left_wrist_0_rgb')):
            images[dst]=[Image.fromarray(x.byte().cpu().permute(1,2,0).contiguous().numpy()) for x in history['decoded_images'][src]]
        text=re.sub(r'[^\w\s]','',item['metadata']['instruction'].lower())
        content=self.processor._get_vlm_inputs(self.modality['video']['modality_keys'],images,self.processor.eval_image_transform,text)
        out=self.policy.collator([content])['inputs']
        out={k:v.to('cuda',dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) if isinstance(v,torch.Tensor) else v for k,v in out.items()}
        raw=item['states']['mobile12'].float().cuda()
        raw=raw[torch.tensor(list(range(7,14))+[14,15]+list(range(7)),device='cuda')]
        valid=~torch.isclose(self.low,self.high,rtol=1e-5,atol=1e-8)
        # Native helper casts the fractional division to source dtype before
        # multiplying2 and subtracting1, then clips.
        frac=((raw.double()-self.low)/torch.where(valid,self.high-self.low,1)).to(raw.dtype)
        state=torch.where(valid,2*frac-1,0).clamp(-1,1)
        out['state']=F.pad(state,(0,48))[None,None].to(torch.bfloat16);out['embodiment_id']=torch.tensor([0],device='cuda')
        self._prepared={key:out};return out
    def run(self,item,seed,capture=True):
        self.last_native_output=None;batch=self.batch(item)
        torch.manual_seed(int(seed));torch.cuda.manual_seed(int(seed))
        with torch.no_grad():
            if capture:
                with self.hidden.capture():out=self.policy.get_action(dict(batch))
            else:out=self.policy.get_action(dict(batch))
        self.last_native_output=out.action_pred.detach().clone()
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)
