from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""PRTS published FAST/CRL base plus its native new continuous-action expert."""
import importlib.machinery
import copy
import json
from pathlib import Path
import sys
import types
import torch
CACHE=Path(str(_assets/'paired'))
CODE=CACHE/'code/prts';BASE=CACHE/'models/prts';RECIPE=CACHE/'models/prts_rc365_recipe'

def imports():
    sys.path[:0]=[str(CACHE/'runtime/newfamily_deps'),str(CACHE/'runtime/prts_deps'),str(CACHE/'runtime/lingbot_deps'),str(_assets/'generation/runtime/xr1_deps'),str(CODE)]
    for name in ('prts','prts.models','prts.data','prts.utils'):
        if name not in sys.modules:
            m=types.ModuleType(name);m.__path__=[str(CODE/name.replace('.','/'))];m.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True);sys.modules[name]=m
    from prts.models.configuration_prts_qwen3_vl import PRTS_FlowMatchingConfig_Qwen3VL
    from prts.models.modeling_prts_qwen3_vl import PRTS_Qwen3VL
    from prts.models.dit_action_head import MoTFlowMatchingHead
    return PRTS_FlowMatchingConfig_Qwen3VL,PRTS_Qwen3VL,MoTFlowMatchingHead

def build(device='meta'):
    Config,Policy,Head=imports()
    config=Config.from_pretrained(str(BASE));config._attn_implementation='sdpa'
    from transformers.modeling_utils import no_init_weights
    with torch.device(device),no_init_weights():
        policy=Policy(config)
        # Retain the unused 18-tensor CRL projector to match the 769-tensor checkpoint layout.
        policy.crl_obs_encoder=copy.deepcopy(policy.crl_action_encoder)
    recipe=json.loads((RECIPE/'config.json').read_text())
    config.action_chunk_size=recipe['action_chunk_size'];config.num_denoise_steps=recipe['num_denoise_steps'];config.dit_action_head_config=recipe['dit_action_head_config'];config.flow_matching_action_loss_weight=1.
    torch.manual_seed(2026)
    with torch.device(device):
        policy.dit_action_head=Head(action_dim=config.max_action_dim,action_chunk_size=config.action_chunk_size,vlm_config=config.text_config,num_inference_timesteps=config.num_denoise_steps,config=config.dit_action_head_config)
        policy.dit_action_head.apply(policy._initialize_weights)
    policy.flow_matching_action_loss_weight=1.;policy.use_mot_action_expert=True
    return policy

from contextlib import contextmanager
class Capture:
    def __init__(self,owner):
        self.owner=owner;self.nodes=[];self.noises=[];self.horizon=32
        self.layers=owner.policy.dit_action_head.dit.blocks
    def select(self,value):return value[:,-32:]
    def select_depth(self,value):return self.select(value)
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.x=None;self.t=None;self.H=None
        head=self.owner.policy.dit_action_head;randn=torch.randn
        prepare=head._prepare_action_embeds;condition=head._compute_adarms_cond
        def draw(*a,**kw):
            value=randn(*a,**kw);self.noises.append(value.detach().clone());return value
        def action(actions,*a,**kw):self.x=actions.detach().clone();return prepare(actions,*a,**kw)
        def time(t,*a,**kw):self.t=t.detach().clone();return condition(t,*a,**kw)
        def before(module,args):self.H=args[0].detach().clone()
        def after(module,args,value):self.nodes.append(dict(g=len(self.nodes),x=self.x,t=self.t,H=self.H,Y=value.detach().clone()))
        hooks=[head.action_out_proj.register_forward_pre_hook(before),head.action_out_proj.register_forward_hook(after)]
        head._prepare_action_embeds=action;head._compute_adarms_cond=time;torch.randn=draw
        try:yield self
        finally:
            head._prepare_action_embeds=prepare;head._compute_adarms_cond=condition;torch.randn=randn
            for h in hooks:h.remove()
    def clean_estimate(self,node):return node['x'].float()+(1-node['t'].float().reshape(-1)[0]/1000)*node['Y'].float()

def processor():
    imports()
    from prts.models.processing_prts_qwen3_vl import PRTS_Qwen3VLProcessor
    return PRTS_Qwen3VLProcessor.from_pretrained(str(RECIPE),local_files_only=True,use_fast=True)

class Native:
    def __init__(self,mid=32,bench='robocasa365'):
        if mid!=32 or bench!='robocasa365':raise ValueError('PRTS native newly initialized action expert and published Casa profile required')
        from ..core import bootstrap
        bootstrap();self.policy=build('cuda')
        # Match native inferenceBF16 before restoring sharded parameters, so
        # no full FP32 destination plus GPU shard coexist unnecessarily.
        for parameter in self.policy.parameters():
            if parameter.is_floating_point():parameter.data=parameter.data.to(dtype=torch.bfloat16)
        from safetensors.torch import load_file
        expected=set(self.policy.state_dict());newhead={k for k in expected if k.startswith('dit_action_head.')};loaded=set();files=[]
        for path in sorted(BASE.glob('model-*-of-*.safetensors')):
            state=load_file(str(path),device='cuda',backend='pread')
            if loaded.intersection(state) or set(state)-(expected-newhead):raise RuntimeError('PRTS original base identity or continuous head unexpectedly present')
            result=self.policy.load_state_dict(state,strict=False)
            if result.unexpected_keys:raise RuntimeError('PRTS unrecognized base tensor')
            loaded.update(state);files.append(dict(path=str(path),bytes=path.stat().st_size,mtime=path.stat().st_mtime));del state
        if loaded!=(expected-newhead):raise RuntimeError(('PRTS missing original tensors',sorted(expected-newhead-loaded)))
        for parameter in self.policy.parameters():
            if parameter.is_floating_point():parameter.data=parameter.data.to(dtype=torch.bfloat16)
        self.policy.eval().requires_grad_(False)
        self.processor=processor()
        stats=json.loads((RECIPE/'statistics.json').read_text());state=stats['stats']['observation.state']
        self.low=torch.tensor(state['q01'],device='cuda',dtype=torch.float32);self.high=torch.tensor(state['q99'],device='cuda',dtype=torch.float32)
        self.mid=mid;self.bench=bench;self.adapter=self;self.model=self.policy;self.init_path=BASE;self.checkpoint=str(BASE)
        self.init_scope='native_new_action_head: PRTS-4B FAST/CRL base (769 tensors) with seed-2026 MoT expert (659 tensors)'
        self.contract=dict(model_id=32,benchmark=bench,base_stage='native_new_action_head',native_horizon=32,native_action_channels=32,effective_channels=list(range(12)),padding_channels=list(range(12,32)),H_width=1024,H_module='dit_action_head.action_out_proj input',H_position='original36-block MoT expert final AdaRMSNorm output',NFE=5,prediction_type='flow_derivative',time_direction='noise0_to_clean1',alpha='t/1000',sigma='1-t/1000',U_formula='x+(1-t/1000)*Y',source_revision='c9b60a0b22f00b6f989f4cfbabd760453ae71168',code_revision='15cd007afed891c1f28c69ec54dcb2d164805a2b',profile_revision='e1a15a68cf95a30effd8f4ea80a7954e652f8270',normalization='published state16 q01/q99 (STATE=QUANTILE), Torch FP32, textual 0..1000 clamp',normalization_metadata_difference='official W&B training run6ggl040i and statistics schema2 use observation_state_mode=MIN_MAX; fixed official serving code executes QUANTILE; preserve released deployment path and disclose train/deploy difference',last_native_output_identity='normalized_native_action32x32',camera_order=['robot0_agentview_left','robot0_agentview_right','robot0_eye_in_hand'],camera_order_provenance='canonical three-view order',prompt_crl_markers=False,image_min_pixels=65536,image_max_pixels=147456,continuous_head_pretrained=False,new_head_seed=2026,new_head_parameters=sum(v.numel() for v in self.policy.dit_action_head.parameters()),released_CRL_obs_projector='18 published tensors retained/restored using same native projector class; unused by sample_actions',attention_backend='original TorchSDPA fallback; original unfused RoPE/RMSNorm fallback',camera_order_uncertainty='benchmark source camera order',weights_strictly_restored=True,spectral_buffers='retain original constructor precision; cast real model parameters only',depth_tap='actual36 native action MoT blocks; no VLM layers')
        self.initialization=dict(source_checkpoint=str(BASE),files=files,loaded_tensors=len(loaded),new_head_tensors=len(newhead),target_weights_loaded=False,normalization_source=str(RECIPE/'statistics.json'),processor_source=str(RECIPE))
        self.hidden=Capture(self);self._prepared={}
        
    def batch(self,item):
        from PIL import Image
        from qwen_vl_utils import process_vision_info
        from prts.constants import SYSTEM_MESSAGE
        key=item['metadata'].get('observation_id',item['metadata'].get('source_query_id'))
        if key in self._prepared:return self._prepared[key]
        raw=item['states']['mobile12'].float().cuda()
        normalized=(raw-self.low)/(self.high-self.low+1e-8)*2-1
        values=((normalized+1)/2*1000).to(torch.int32).clamp(-1,1000)
        cameras=(('robot0_agentview_left','base_0_rgb'),('robot0_agentview_right','right_wrist_0_rgb'),('robot0_eye_in_hand','left_wrist_0_rgb'))
        images=[];blocks=[]
        for name,cam in cameras:
            value=item['decoded_images'][cam].byte().cpu().permute(1,2,0).contiguous()
            image=Image.fromarray(value.numpy())
            message=[dict(role='user',content=[dict(type='image',image=image,min_pixels=65536,max_pixels=147456)])]
            pictures,_=process_vision_info(message,image_patch_size=16);images.append(pictures[0])
            display=('camera_'+name).replace('_',' ').capitalize()
            blocks.append(f'{display}: <|vision_start|><|image_pad|><|vision_end|>\n')
        instruction=item['metadata']['instruction'].lower().strip().rstrip('.').capitalize()+'.'
        state=' '.join(str(x) for x in values.tolist())
        # Match PRTSInterface._process_obs default marker flag.
        content=''.join(blocks)+f'Proprioception (normalized to 0-1000 scale): {state}\nInstruction: {instruction}\nPredict the next action chunk in low-level robotics action format.'
        text=f'<|im_start|>system\n{SYSTEM_MESSAGE}<|im_end|>\n<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n'
        out=self.processor(text=[text],images=images,videos=None,padding=False,do_resize=False,return_tensors='pt')
        out={k:v.cuda().to(torch.bfloat16 if v.is_floating_point() else v.dtype) for k,v in out.items()}
        out['attention_mask']=torch.ones_like(out['input_ids'],dtype=torch.bool)
        mask=torch.zeros((1,32,32),device='cuda');mask[...,:12]=1;out['action_dof_mask']=mask
        self._prepared={key:out};return out
    def run(self,item,seed,capture=True):
        self.last_native_output=None;batch=self.batch(item)
        torch.manual_seed(int(seed));torch.cuda.manual_seed(int(seed))
        with torch.no_grad():
            if capture:
                with self.hidden.capture():out,_=self.policy.sample_actions(**batch)
            else:out,_=self.policy.sample_actions(**batch)
        self.last_native_output=out.detach().clone()
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)
