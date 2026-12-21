from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""RDT base inference with 64-slot DPM and two-frame input."""
import json
from pathlib import Path
import sys
import torch
from native_backends.v6_12.generation_target import rdt as source
from . import activate
CACHE=Path(str(_assets/'generation'))

class Native:
    readout_family=source.Branch.readout_family
    prefix_without_wrapper_safe=True
    def __init__(self,mid=22,bench='robotwin',board=None):
        if mid!=22 or bench!='robotwin' or board is not None:raise ValueError('RDT native Twin only')
        core,_=activate();Runner,RDT,mapping=source.imports()
        from transformers import AutoImageProcessor,SiglipVisionModel
        config=json.loads((CACHE/'models/rdt/config.json').read_text())
        original=RDT.initialize_weights;RDT.initialize_weights=lambda model:model.to(model.dtype)
        try:
            with torch.device('cuda'):
                self.policy=Runner(action_dim=128,pred_horizon=64,config=config,lang_token_dim=4096,img_token_dim=1152,state_token_dim=128,
                    max_lang_cond_len=1024,img_cond_len=4374,lang_pos_embed_config=config['lang_pos_embed_config'],img_pos_embed_config=config['img_pos_embed_config'],dtype=torch.bfloat16)
        finally:RDT.initialize_weights=original
        from diffusers import DDPMScheduler,DPMSolverMultistepScheduler
        s=config['noise_scheduler']
        self.policy.noise_scheduler=DDPMScheduler(num_train_timesteps=s['num_train_timesteps'],beta_schedule=s['beta_schedule'],prediction_type=s['prediction_type'],clip_sample=s['clip_sample'])
        self.policy.noise_scheduler_sample=DPMSolverMultistepScheduler(num_train_timesteps=s['num_train_timesteps'],beta_schedule=s['beta_schedule'],prediction_type=s['prediction_type'])
        self.init_path=CACHE/'models/rdt/pytorch_model.bin'
        weights=torch.load(self.init_path,map_location='cpu',mmap=True,weights_only=False)
        loading=self.policy.load_state_dict(weights,strict=True);keys=len(weights);del weights
        self.policy.to('cuda',dtype=torch.bfloat16).eval().requires_grad_(False)
        self.vision,vision_load=SiglipVisionModel.from_pretrained(CACHE/'models/siglip',local_files_only=True,torch_dtype=torch.bfloat16,output_loading_info=True)
        self.vision.cuda().eval().requires_grad_(False)
        self.processor=AutoImageProcessor.from_pretrained(CACHE/'models/siglip',local_files_only=True,use_fast=True)
        self.indices=[mapping[f'left_arm_joint_{i}_pos'] for i in range(6)]+[mapping['left_gripper_open']]+[mapping[f'right_arm_joint_{i}_pos'] for i in range(6)]+[mapping['right_gripper_open']]
        self.mid=mid;self.bench=self.benchmark=bench;self.adapter=self;self.model=self.policy;self.checkpoint=str(self.init_path)
        self.hidden=source.Capture(self,mid);self._prepared={};self.context={};self.text_encoder=None;self.text_cache={}
        self.init_scope='action_pretrained_base; RDT1B official base eb09036cc64ca4945051acbd1bd581d30a1d7711; all618 native action/adaptor parameters restored; no Twin posttrain parameters'
        self.contract=self.hidden.generation_contract()
        self.contract.update(benchmark=bench,base_stage='action_pretrained_base',requires_history=False,normalization='native XPolicyLab RDT_1B RobodojoModel raw joint14 embedding; no gripper scaling',
            input='real immediately preceding frame and current frame; 3 cameras each; fixed source text cached using original T5 encoder; 25Hz native control-frequency condition',
            images='native source Branch.images SigLIP fast processor; square127 padding before original384 processing; prior/current head,right,left order',
            native_precision='BF16 original RDT inference graph',source_revision='128e626278ef753fa8a86b16e3425a6359388b4c',weight_revision='eb09036cc64ca4945051acbd1bd581d30a1d7711',target_weights_loaded=False)
        
    extra=source.Branch.extra
    pack=source.Branch.pack
    images=source.Branch.images
    def batch(self,item):
        key=item['metadata']['observation_id']
        if key in self._prepared:return self._prepared[key]
        from native_backends.v6_12.generation_target.text import encode
        text=encode(item['metadata']['instruction'])
        state=self.pack(item['states']['joint'].to('cuda',dtype=torch.bfloat16)[None,None])
        mask=torch.zeros_like(state);mask[...,self.indices]=1
        batch=dict(lang_tokens=text['embedding'].to(torch.bfloat16),lang_attn_mask=text['attention_mask'].bool(),img_tokens=self.images(item,False).to(torch.bfloat16),
            state_tokens=state,action_mask=mask,ctrl_freqs=torch.tensor([25],device='cuda'))
        self._prepared={key:batch};return batch
    def run(self,item,seed,capture=True):
        batch=self.batch(item);torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
        with torch.no_grad():
            if capture:
                with self.hidden.capture():result=self.policy.predict_action(**batch)
            else:result=self.policy.predict_action(**batch)
        self.last_native_output=result[...,self.indices].float()
        return self.last_native_output,{},list(self.hidden.nodes),list(self.hidden.noises)
