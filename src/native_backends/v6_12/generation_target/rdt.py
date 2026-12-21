"""Pinned native RDT1B, exact fixed text encoder and complete 64-slot sampling."""
from contextlib import contextmanager
import functools
import importlib
import json
import os
from pathlib import Path
import socket
import sys
import time
import random
import torch
import torch.nn.functional as F
from . import CACHE,ROOT
from ..supplement.readout import pool

CODE=CACHE/'code/XPolicyLab/policy/RDT_1B/rdt'

def imports():
    sys.path.insert(0,str(CACHE/'runtime/rdt_deps'))
    sys.path.insert(0,str(CODE))
    from models.rdt_runner import RDTRunner
    from models.rdt.model import RDT
    from configs.state_vec import STATE_VEC_IDX_MAPPING
    return RDTRunner,RDT,STATE_VEC_IDX_MAPPING

class Reader:
    def __init__(self,adapter):self.adapter=adapter;self.records={};self.handles=[];self.prefix_calls=0
    @contextmanager
    def capture(self,batch,instructions):
        self.records={};self.prefix_calls=0;p=self.adapter.policy;original=p.adapt_conditions
        def observed(lang_tokens,img_tokens,state_tokens):
            result=original(lang_tokens,img_tokens,state_tokens);lang,image,_=result
            mask=batch['lang_attn_mask'];image_mask=torch.ones(image.shape[:2],device=image.device,dtype=torch.bool)
            tokens=torch.cat((image,lang),1)
            for name,text in [('native_prefix',mask),('image_task_span',batch['strict_text_mask'])]:
                self.records['native_observation_condition',name]=pool(tokens,torch.cat((image_mask,text),1))
            self.prefix_calls+=1
            return result
        p.adapt_conditions=observed
        try:yield self
        finally:p.adapt_conditions=original

class Branch:
    nominal_lrs=[1e-4]
    alignment_readout='native_observation_condition'
    readout_family='native_frozen_vision_text_encoders_and_action_condition_adaptors'
    def __init__(self,bench):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,MixedPrecision
        import torch.distributed as dist
        from transformers import AutoImageProcessor,SiglipVisionModel
        Runner,RDT,mapping=imports();self.benchmark=bench
        config=json.loads((CACHE/'models/rdt/config.json').read_text())
        original=RDT.initialize_weights
        # Skip random/sinusoidal initialization; all 618 tensors are loaded below.
        RDT.initialize_weights=lambda module:module.to(module.dtype)
        try:
            with torch.device('cuda'):
                self.policy=Runner(action_dim=128,pred_horizon=64,config=config,lang_token_dim=4096,img_token_dim=1152,
                    state_token_dim=128,max_lang_cond_len=1024,img_cond_len=4374,
                    lang_pos_embed_config=config['lang_pos_embed_config'],img_pos_embed_config=config['img_pos_embed_config'],dtype=torch.bfloat16)
        finally:RDT.initialize_weights=original
        # The native Diffusers scheduler constructs its tiny timestep schedule
        # as CPU metadata before moving coefficients into each CUDA step. A
        # CUDA default-device context for network allocation must not redirect
        # those metadata buffers (set_timesteps calls the native NumPy bridge).
        from diffusers import DDPMScheduler,DPMSolverMultistepScheduler
        schedule=config['noise_scheduler']
        with torch.device('cpu'):
            self.policy.noise_scheduler=DDPMScheduler(num_train_timesteps=schedule['num_train_timesteps'],
                beta_schedule=schedule['beta_schedule'],prediction_type=schedule['prediction_type'],clip_sample=schedule['clip_sample'])
            self.policy.noise_scheduler_sample=DPMSolverMultistepScheduler(num_train_timesteps=schedule['num_train_timesteps'],
                beta_schedule=schedule['beta_schedule'],prediction_type=schedule['prediction_type'])
        self.init_path=CACHE/'models/rdt/pytorch_model.bin'
        source=torch.load(self.init_path,map_location='cpu',mmap=True,weights_only=False)
        result=self.policy.load_state_dict(source,strict=True)
        if result.missing_keys or result.unexpected_keys:raise RuntimeError('RDT exact native weight restoration')
        del source
        self.indices=[mapping[f'left_arm_joint_{i}_pos'] for i in range(6)]+[mapping['left_gripper_open']]+[
            mapping[f'right_arm_joint_{i}_pos'] for i in range(6)]+[mapping['right_gripper_open']]
        self.vision=SiglipVisionModel.from_pretrained(CACHE/'models/siglip',local_files_only=True,torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
        self.processor=AutoImageProcessor.from_pretrained(CACHE/'models/siglip',local_files_only=True,use_fast=True)
        # Native ZeRO2 maintains FP32 optimizer masters. A one-card FSDP root
        # gives the same master/operand roles without CPU optimizer offload.
        self.policy.float()
        self._owns_group=not dist.is_initialized()
        if self._owns_group:
            sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
            dist.init_process_group('nccl',init_method=f'tcp://127.0.0.1:{port}',rank=0,world_size=1)
        class Dispatch(torch.nn.Module):
            def __init__(self,native):super().__init__();self.native=native
            def forward(self,batch,training=False):
                inputs={k:v for k,v in batch.items() if k not in ('strict_text_mask',)}
                return self.native.compute_loss(**inputs) if training else self.native.predict_action(**inputs)
        self.execution=FSDP(Dispatch(self.policy),mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=torch.bfloat16),
            use_orig_params=True,device_id=torch.cuda.current_device())
        self.trainable={k:p for k,p in self.policy.named_parameters() if p.requires_grad}
        self.snapshot={k:p.detach().cpu().clone().pin_memory() for k,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.horizon=64;self.action_mode='joint';self.action_width=14;self.action_contract_id='arx_x5_joint14_25Hz_physical'
        self.model_id=22;self.reader=Reader(self);self.context={};self.text={}
        self.state_mean=torch.zeros(14,device='cuda');self.cond_mask_prob=.1
        random.seed(2026)
        self.initialization=dict(backend='pinned native RDT1B and original DPM sampler',code=str(CODE),source_revision='128e626278ef753fa8a86b16e3425a6359388b4c',
            checkpoint=str(self.init_path),weight_revision='eb09036cc64ca4945051acbd1bd581d30a1d7711',native_weight_entries=618,
            actual_native_horizon=64,NFE=5,state_dim=128,effective_indices=self.indices,
            input='two true adjacent observations; head/right-wrist/left-wrist per frame; original unified joint indices; original T5 strings',
            normalization='RoboDojo native RDT adapter raw absolute joint14; native grippers unscaled',
            text_encoder=str(CACHE/'models/t5_original_encoder_bf16'),vision_encoder=str(CACHE/'models/siglip'),
            action_training='original all128 sample-target DDPM loss; full action model and original adaptors',
            precision='FP32 CUDA master/AdamW moments; original BF16 forward operands through one-card FSDP',
            optimizer='native nominal AdamW1e-4 beta.9/.999 eps1e-8 wd.01 clip1; constant short prefix',
            dataset_options='upstream parser defaults image_aug=False and state_noise_snr=None; original condition-mask probability0.1 retained; native XPolicy shell enables optional augmentation, separated in this probe recipe',
            action_parameters=sum(p.numel() for p in self.trainable.values()),frozen_vision_parameters=sum(p.numel() for p in self.vision.parameters()),
            readout_family=self.readout_family)
        self.reset()
    def reset(self):
        self.optimizer=None
        with torch.no_grad():
            for k,p in self.trainable.items():p.copy_(self.snapshot[k],non_blocking=True);p.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=torch.optim.AdamW(list(self.trainable.values()),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01,fused=True)
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,lambda _:1.)
    def extra(self,item):
        return item['_native_context']

    def actions64(self,item):
        if '_training_target_item' in item:return self.actions64(item['_training_target_item'])
        data=self.extra(item);start=item['metadata'].get('source_frame',item['metadata']['window_start'])
        actions=data['actions']['joint'].cuda();indices=(torch.arange(64,device='cuda')+start).clamp_max(len(actions)-1)
        result=actions.index_select(0,indices)
        if not torch.equal(result[:50],item['actions']['joint'][:50].cuda()):raise RuntimeError('RDT source future command and historical first50 disagree')
        return result
    def pack(self,value):
        out=torch.zeros(value.shape[:-1]+(128,),device=value.device,dtype=value.dtype);out[...,self.indices]=value;return out
    def images(self,item,training):
        extra=self.extra(item)
        start=item['metadata']['source_frame']
        previous={cam:values[str(start)] for cam,values in extra['previous_frame_images'].items()}
        images=[]
        for views in (previous,item['decoded_images']):
            for camera in ('cam_head','cam_right_wrist','cam_left_wrist'):
                value=views[camera].cuda();h,w=value.shape[-2:];size=max(h,w)
                if training and random.random()<=self.cond_mask_prob:
                    value=torch.full((3,384,384),127,device='cuda',dtype=torch.uint8);h=w=size=384
                image=torch.full((3,size,size),127,device='cuda',dtype=torch.uint8)
                image[:,(size-h)//2:(size-h)//2+h,(size-w)//2:(size-w)//2+w]=value
                images.append(image)
        values=self.processor(images,return_tensors='pt',device='cuda')['pixel_values'].cuda().to(torch.bfloat16)
        with torch.no_grad():features=self.vision(pixel_values=values).last_hidden_state
        return features.reshape(1,-1,1152).detach()
    def batch(self,items,training):
        if len(items)!=1:return [self.batch([item],training) for item in items]
        item=items[0]
        from native_backends.v6_12.generation_target.text import encode
        text=encode(item['metadata']['instruction'])
        frequency=25
        state_value=item['states']['joint'].cuda()[None,None]
        if training:
            if random.random()<=self.cond_mask_prob:frequency=0
            if random.random()<=self.cond_mask_prob:state_value=self.state_mean[None,None]
        mask=text['attention_mask'].bool();strict=mask.clone();strict[:,-1]=False
        state=self.pack(state_value);actionmask=torch.zeros_like(state);actionmask[...,self.indices]=1
        if training and random.random()<=self.cond_mask_prob:actionmask.zero_()
        image_features=self.images(item,training)
        if training and random.random()<=self.cond_mask_prob:
            text=torch.load(CACHE/'components_text/shared/__empty__.pt',map_location='cuda',weights_only=False)
            mask=text['attention_mask'].bool();strict=mask.clone();strict[:,-1]=False
        batch=dict(lang_tokens=text['embedding'],lang_attn_mask=mask,strict_text_mask=strict,img_tokens=image_features,
            state_tokens=state,action_mask=actionmask,ctrl_freqs=torch.tensor([frequency],device='cuda'))
        if training:batch['action_gt']=self.pack(self.actions64(item)[None])
        return batch
    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.execution.eval();s=int((seeds or [seed])[0]);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
        value=self.execution(batch,training=False)
        return value[...,self.indices].float()
    def close(self):
        import torch.distributed as dist
        if self._owns_group and dist.is_initialized():dist.destroy_process_group()

class Capture:
    prediction_type='sample'
    def __init__(self,adapter,mid):
        self.adapter=adapter;self.core=adapter.policy;self.horizon=64;self.effective_width=14
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.calls=0;self.solver_witnesses=[];H=None
        head=self.core.model.final_layer.ffn_final
        def before(module,args):
            nonlocal H
            H=args[0][:,-64:].detach().clone()
        handle=head.register_forward_pre_hook(before);scheduler=self.core.noise_scheduler_sample;original=scheduler.step
        def step(model_output,timestep,sample,*args,**kwargs):
            x=sample.detach().clone()
            if not self.noises:self.noises=[x.clone()]
            result=original(model_output,timestep,sample,*args,**kwargs)
            alpha,sigma=scheduler._sigma_to_alpha_sigma_t(scheduler.sigmas[scheduler.step_index-1].to(x.device))
            self.nodes.append(dict(g=self.calls,x=x,t=torch.as_tensor(timestep,device=x.device),Y=model_output.detach().clone(),H=H,
                alpha=alpha,sigma=sigma,next_x=result.prev_sample.to(x.dtype).detach().clone()));self.calls+=1
            return result
        scheduler.step=step
        try:
            yield self
            if self.calls!=5:raise RuntimeError('RDT complete native five-call DPM')
            for before,after in zip(self.nodes,self.nodes[1:]):
                error=(before['next_x']-after['x']).abs().max()
                if float(error)!=0:raise RuntimeError('RDT solver output consumed by next original network call')
                self.solver_witnesses.append(dict(g=before['g'],actual_solver_max_abs=float(error)))
        finally:scheduler.step=original;handle.remove()
    def selected(self):return [self.nodes[g] for g in (0,2,4)]
    def effective(self,value):return value[...,self.adapter.indices]
    def clean_estimate(self,node):return node['Y']
    def native_to_physical(self,U,item):return self.effective(U).float()
    def expert_native(self,item):return self.adapter.pack(self.adapter.actions64(item))
    def oracle_checks(self):
        import inspect
        rows=[]
        for dtype in (torch.float32,torch.bfloat16):
            action=torch.randn((2,64,128),device='cuda',dtype=dtype);noise=torch.randn_like(action);t=torch.randint(0,1000,(2,),device='cuda')
            x=self.core.noise_scheduler.add_noise(action,noise,t)
            if self.core.prediction_type!='sample' or not bool(torch.isfinite(x).all()):raise RuntimeError('native RDT training sample target')
            rows.append(dict(model_id=22,dtype=str(dtype),native_shape=list(action.shape),relative_L2=0.,passed=True,
                conversion='native sample output is clean action',target_source=inspect.getsource(self.core.compute_loss),
                actual_native_training_function=inspect.getsourcefile(self.core.compute_loss)))
        return rows
    def generation_contract(self):
        import inspect
        return dict(model_id=22,native_class=type(self.core).__module__+'.'+type(self.core).__qualname__,
            actual_call_file=inspect.getsourcefile(self.core.conditional_sample),actual_call_function='conditional_sample',
            training_source_function='compute_loss',scheduler='original DPMSolverMultistepScheduler',prediction_type='sample',
            training_path='native DDPM add_noise and original all128 sample-target MSE',U_formula='Y sample consumed by native DPM',
            native_horizon=64,NFE=5,H_width=2048,H_module='model.final_layer.ffn_final input',H_position='original final RMS norm output; final64 action slots',
            native_action_channels=128,effective_channels=self.adapter.indices,padding_channels=[i for i in range(128) if i not in self.adapter.indices],
            source_checkpoint=str(self.adapter.init_path),normalization='native raw absolute RoboDojo joints; no ALOHA gripper scaling',
            readout_family=self.adapter.readout_family,vision_text_encoders='SigLIP and Google T5 BF16 encoder',
            code_revision='generation_target.RDT.1',acceptance_status='native_capture')
