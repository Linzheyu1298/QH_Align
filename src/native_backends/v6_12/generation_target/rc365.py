from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""Official RC state16/action12 contract and bounded GPU episode decoding."""
from collections import OrderedDict
import concurrent.futures
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F
from . import ROOT,CACHE
from .native_capture import PiGenerationCapture
from contextlib import contextmanager
from ..supplement.readout import PiReadout,pool

STATE_PERM=(7,8,9,10,11,12,13,0,1,2,3,4,5,6,14,15)
ACTION_PERM=(5,6,7,8,9,10,11,0,1,2,3,4)
CAMERAS={'base_0_rgb':'observation.images.robot0_agentview_left',
         'left_wrist_0_rgb':'observation.images.robot0_eye_in_hand',
         'right_wrist_0_rgb':'observation.images.robot0_agentview_right'}


def resize(image):
    h,w=image.shape[-2:];ratio=max(w/224,h/224);nh,nw=int(h/ratio),int(w/ratio)
    value=F.interpolate(image[None].float(),size=(nh,nw),mode='bilinear',align_corners=False,antialias=True)[0].round().clamp(0,255).to(torch.uint8)
    out=torch.zeros((3,224,224),device=image.device,dtype=torch.uint8)
    top,left=(224-nh)//2,(224-nw)//2;out[:,top:top+nh,left:left+nw]=value
    return out.permute(1,2,0).contiguous()

class PiBranch:
    def __init__(self,mid,origin='base'):
        from native_backends.pi_runtime import load_pi
        variant=('pi05' if mid==1 else 'pi0')+('_robocasa_human300' if origin=='eval' else '_base')
        self.runtime=load_pi(variant,backend='rc365_fast_openpi')
        self.policy=self.runtime.model;self.model_id=mid;self.microbatch=2
        self.runtime.asset=dict(self.runtime.asset,max_token_len=200 if mid==1 else 96)
        self.origin=origin;self.init_path=Path(self.runtime.asset.get('weights_file',self.runtime.asset.get('params_root')));self.horizon=50
        self.action_width=12;self.action_mode='mobile12';self.action_contract_id='RC365_complete_mobile_action12_state16_20Hz'
        self.stats_payload=_assets/'casa'/('pi05' if mid==1 else 'pi0')/'norm_stats.json'
        raw=json.loads(self.stats_payload.read_text())['norm_stats']
        self.stats={k:{f:torch.tensor(v,device='cuda',dtype=torch.float32) for f,v in fields.items() if v is not None} for k,fields in raw.items()}
        self.trainable={k:p for k,p in self.policy.named_parameters() if p.requires_grad}
        self.snapshot=self.runtime.initial
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.initialization=dict(backend='rc365_fast_openpi',backend_source=self.runtime.backend_source,
            mapping=self.runtime.parameter_mapping,normalization='zscore',
            statistics_source=str(self.stats_payload),statistics_fit_on_current_holdout=False,
            full_state_channels=16,full_action_channels=12,state_permutation=list(STATE_PERM),action_permutation=list(ACTION_PERM),
            cameras=CAMERAS,pi0_active_camera_count=2,pi05_active_camera_count=3,
            image_backend='GPU NVDEC RGBP; CUDA bilinear antialias rounded uint8',
            optimizer='constant nominal2.5e-5, native RC AdamW beta.9/.95 epsilon1e-8 decay1e-10 clip1',
            trainable_scope='existing platform full FP32 action expert/projections; frozen BF16 VLM',
            source_recipe=str(_assets/'casa/code/robocasa_openpi-5a6beda9ff99da30b4e1b59320f6a32971d7c397/src/openpi/training/config.py'))
        self.reset()
    def reset(self):
        self.optimizer=None;self.runtime.restore_initial()
        torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=torch.optim.AdamW(list(self.trainable.values()),lr=2.5e-5,betas=(.9,.95),eps=1e-8,weight_decay=1e-10)
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,lambda _:1.)
    def normalize(self,value,key):
        stat=self.stats[key]
        return (value-stat['mean'])/(stat['std']+1e-6)
    def unnormalize(self,value,key):
        stat=self.stats[key]
        return value*(stat['std']+1e-6)+stat['mean']
    def encode(self,action):return self.normalize(F.pad(action[...,ACTION_PERM],(0,20)),'actions')
    def decode(self,native):
        full=self.unnormalize(native.float(),'actions')[...,:12]
        return full.index_select(-1,torch.argsort(torch.tensor(ACTION_PERM,device=full.device)))
    def batch(self,items,training):
        from native_backends.pi_runtime import make_batch
        raw=torch.stack([i['states']['mobile12'] for i in items]);state=self.normalize(F.pad(raw[:,STATE_PERM],(0,16)),'state')
        active=list(CAMERAS)[:3 if self.model_id==1 else 2]
        images={k:torch.stack([resize(i['decoded_images'][k]) for i in items]) for k in active}
        batch=make_batch(self.runtime.asset,images,state,[i['metadata']['instruction'] for i in items])
        out=dict(pi_batch=batch,physical_state=raw)
        if training:out['normalized_actions']=self.encode(torch.stack([i['actions']['mobile12'] for i in items]))
        return out
    def observation(self,batch):
        from openpi.models.model import Observation
        b=batch['pi_batch']
        return Observation(images={k:v.permute(0,3,1,2).contiguous().float()/255*2-1 for k,v in b.images.items()},
            image_masks=b.image_masks,state=b.state,tokenized_prompt=b.tokens.long(),tokenized_prompt_mask=b.token_mask)
    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.policy.eval();seeds=seeds or [seed]
        noise=torch.stack([torch.randn((50,32),device='cuda',generator=torch.Generator(device='cuda').manual_seed(int(s))) for s in seeds])
        with torch.autocast('cuda',dtype=torch.bfloat16):native=self.policy.sample_actions('cuda:0',self.observation(batch),noise=noise,num_steps=10)
        return self.decode(native)
    def close(self):self.runtime.release_fit()

class Capture(PiGenerationCapture):
    def __init__(self,adapter,mid):super().__init__(adapter,mid);self.effective_width=12
    def native_to_physical(self,U,item):return self.adapter.decode(U)
    def expert_native(self,item):return self.adapter.encode(item['actions']['mobile12'])
    def generation_contract(self):
        row=super().generation_contract()
        row.update(effective_channels=list(range(12)),padding_channels=list(range(12,32)),
            physical_action_contract='original mobile action12; base4/mode1/EEposition3/EEaxis-angle3/gripper1 retained',
            native_unit='official RC fixed32 normalizer applied to official permuted12 padded action',
            physical_unit='official action12 units; state16 mobile base position/quaternion and EE position/quaternion/gripper qpos',
            state_action_stats_source=str(self.adapter.stats_payload),code_revision='generation_target.RC365.Pi.1')
        return row

class PrefixReadout(PiReadout):
    """Pool only positions admitted by the actual official camera mask."""
    @contextmanager
    def capture(self,batch,instructions):
        self.actual_image_masks=list(batch['pi_batch'].image_masks.values())
        with super().capture(batch,instructions):yield self
    def _store(self,name,hidden,kind):
        b,length,_=hidden.shape;text_len=self.lang_mask.shape[-1];n_image=length-text_len
        if n_image%len(self.actual_image_masks):raise RuntimeError('RC camera/token partition')
        width=n_image//len(self.actual_image_masks)
        image=torch.cat([v[:,None].expand(b,width) for v in self.actual_image_masks],-1)
        zeros=torch.zeros_like(image);textzeros=torch.zeros_like(self.lang_mask)
        native={'V':torch.cat((image,textzeros),-1),'T':torch.cat((zeros,self.lang_mask),-1),'VT':torch.cat((image,self.lang_mask),-1)}
        self.records[name,'native_prefix']=pool(hidden,native[kind])
        if self.task_span is not None:
            text=self.task_span&self.lang_mask
            masks={'V':native['V'],'T':torch.cat((zeros,text),-1),'VT':torch.cat((image,text),-1)}
            self.records[name,'image_task_span']=pool(hidden,masks[kind])
