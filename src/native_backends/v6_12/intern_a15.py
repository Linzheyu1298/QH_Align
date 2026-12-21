"""RoboDojo A1.5 native action/video adaptation with complete frozen WAN/VAE."""
from __future__ import annotations
import json,types
from pathlib import Path
import torch
import torch.nn.functional as F
from .common import REPO
from .intern_a15_loader import load_native,SOURCE,PROCESSOR


def encode_state(self,data):
    state=F.pad(data['observation.state'],(0,32-data['observation.state'].shape[-1]))
    bins=torch.arange(256,device=state.device,dtype=torch.float64)/128-1
    ids=torch.bucketize((state/3).double(),bins,right=True)-1
    return 'State: '+' '.join(map(str,ids.tolist()))


class InternA15Branch:
    def __init__(self,origin,eval_root,microbatch=1):
        assert microbatch in (1,2,4,8)
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.policy,tokenizer,self.config,receipt=load_native(origin,eval_root,device='cuda:0')
        self.origin=origin;self.microbatch=microbatch;self.init_path=Path(receipt['actor_asset_root'])
        self.horizon=50;self.action_width=14;self.action_mode='joint'
        self.action_contract_id='arx_x5_joint14_25Hz_physical'
        self.trainable={n:p for n,p in self.policy.named_parameters() if p.requires_grad}
        assert self.trainable and not any(n.startswith('model.wan_video_model.') or '.qwen3_5.' in n for n in self.trainable)
        self.snapshot={n:p.detach().to('cpu',copy=True).pin_memory() for n,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        raw=json.loads((Path(eval_root)/'stats.json').read_text())
        assert set(raw)=={'unified_robot'}
        self.raw_stats={k:raw['unified_robot'][k] for k in ('observation.state','action')}
        self.stats={k:{n:torch.tensor(v,device='cuda:0',dtype=torch.float32) for n,v in values.items() if n in ('mean','std')} for k,values in self.raw_stats.items()}
        assert all(len(r['mean'])==14 for r in self.stats.values())
        import yaml
        schema=yaml.safe_load((SOURCE/'src/lerobot/dataset_schemas/configs/unified_robot.yaml').read_text())
        assert schema['action_reorder']==schema['state_reorder'] and schema['action_mode']=='joint'
        self.native_indices=torch.tensor([dst+(i-src) for src,end,dst,_ in schema['action_reorder'] for i in range(src,end)],device='cuda:0',dtype=torch.long)
        assert self.native_indices.tolist()==[0,1,2,3,4,5,7,8,9,10,11,12,13,15]
        self.delta_mask=torch.ones(14,device='cuda:0');self.delta_mask[[6,13]]=0
        from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import InternVLAA15ChatProcessorTransformFn
        self.chats={}
        for mode in ('train','eval'):
            # The deployment's native chat control mode is schema 'joint'.
            # Its independent physical decode still adds joint deltas below.
            chat=InternVLAA15ChatProcessorTransformFn(pretrained_model_name_or_path=str(PROCESSOR),
                tokenize_state=True,max_state_dim=32,max_length=650,mode=mode,action_mode='joint')
            chat._encode_state=types.MethodType(encode_state,chat);self.chats[mode]=chat
        self.initialization={**receipt,'target_statistics':self.raw_stats,'target_schema':schema,
            'normalization':'native fixed target14 mean/std+1e-6; tokenize normalized physical14 padded32 before source-native reorder; identical origins',
            'action_encoding':'joint12 delta to current physical state, grippers6/13 absolute, native unified_robot slots0:6,7,8:14,15 in padded32',
            'native_chat_control_mode':'joint as published deployment; separate joint-delta physical decode preserved',
            'images':'all3 RGB cameras, native bilinear aspect-preserving pad224; head current+12/25/37/50 true source frames for native WAN training target only',
            'microbatch':microbatch,'precision':'native BF16 actor/video/autocast; independent native FP32 VAE, unchanged trainable parameter dtypes; saved physical predictions FP32',
            'adaptation_seed':2026,'optimizer':'native optimizer/scheduler, reset to empty each fit; cumulative8windows/update; clipping native configured norm'}
        self.reset()

    def reset(self):
        self.optimizer=None
        with torch.no_grad():
            for n,p in self.trainable.items():p.copy_(self.snapshot[n],non_blocking=True);p.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=self.config.get_optimizer_preset().build(list(self.trainable.values()))
        self.scheduler=self.config.get_scheduler_preset().build(self.optimizer,512)
        assert not self.optimizer.state

    def reorder(self,physical):
        value=torch.zeros(physical.shape[:-1]+(32,),device=physical.device,dtype=physical.dtype)
        value[...,self.native_indices]=physical
        return value

    def _one(self,item,training):
        from lerobot.transforms.utils import resize_with_pad
        data={'task':item['metadata']['instruction']}
        current_head=None
        for i,camera in enumerate(('cam_head','cam_left_wrist','cam_right_wrist')):
            raw=item['decoded_images'][camera].to('cuda:0',dtype=torch.float32).div_(255)
            image=resize_with_pad(raw,224,224)
            if i==0:current_head=image
            data[f'observation.images.image{i}']=image;data[f'observation.images.image{i}_mask']=True
        state=item['states']['joint'].to('cuda:0');stats=self.stats['observation.state']
        normalized=(state-stats['mean'])/(stats['std']+1e-6)
        data['observation.state']=normalized
        data=self.chats['train' if training else 'eval'](data)
        out={k:(v.to('cuda:0')[None] if torch.is_tensor(v) else v) for k,v in data.items()
            if k.startswith(('observation.','VQA.')) or k in ('vqa_type','label_mode')}
        out['observation.state']=self.reorder(normalized)[None]
        if training:
            stats=self.stats['action'];action=item['actions']['joint'][:50].to('cuda:0')-state[None]*self.delta_mask
            out['action']=self.reorder((action-stats['mean'])/(stats['std']+1e-6))[None]
            frames=[current_head]
            for offset in (12,25,37,50):
                frame=item['decoded_context_images']['cam_head'][offset].to('cuda:0',dtype=torch.float32).div_(255)
                frames.append(resize_with_pad(frame,224,224))
            out['observation.video_frames']=(torch.stack(frames)*2-1)[None]
        return out,state

    def batch(self,samples,training):return [self._one(s,training) for s in samples]

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.policy.eval();values=[];stats=self.stats['action']
        if seeds is None:seeds=[seed+i for i in range(len(batch))]
        for (item,state),seed in zip(batch,seeds):
            torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
            with torch.autocast('cuda',dtype=torch.bfloat16):native=self.policy.predict_action_chunk(item)
            physical=native[...,self.native_indices].float()*(stats['std']+1e-6)+stats['mean']+state[None,None]*self.delta_mask
            values.append(physical)
        return torch.cat(values,0).float()
