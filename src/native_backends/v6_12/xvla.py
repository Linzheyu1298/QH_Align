"""Pinned native X-VLA, identical RoboDojo EE adapter on both origins."""
from __future__ import annotations
from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
import sys
from pathlib import Path
import torch
from .common import DATA,ROOT

SOURCE=ROOT/'sources/XPolicyLab/policy/X_VLA'
BASE=ROOT/'base_assets/m02'


def quaternion_to_rotation6d(q):
    q=q.float()
    norm=q.norm(dim=-1,keepdim=True)
    identity=torch.zeros_like(q);identity[...,0]=1
    q=torch.where(norm<1e-8,identity,q)
    q=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    # scipy Rotation.from_quat normalizes its float32 input again in float64.
    q=q.double();q=q/q.norm(dim=-1,keepdim=True)
    w,x,y,z=q.unbind(-1)
    first=torch.stack((w*w+x*x-y*y-z*z,2*(x*y-z*w),
                       2*(x*y+z*w),w*w-x*x+y*y-z*z,
                       2*(x*z-y*w),2*(y*z+x*w)),-1)
    return first.float()


def rotation6d_to_quaternion(v):
    v=v.float();a1=v[...,0:5:2];a2=v[...,1:6:2]
    b1=a1/a1.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    b2=a2-(b1*a2).sum(-1,keepdim=True)*b1
    b2=b2/b2.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    b3=torch.linalg.cross(b1,b2,dim=-1)
    r=torch.stack((b1,b2,b3),-1)
    a,b,c=r[...,0,0],r[...,1,1],r[...,2,2]
    positive=(a+b+c)>0
    c1=(~positive)&(a>b)&(a>c)
    c2=(~positive)&(~c1)&(b>c)
    masks=(positive,c1,c2,(~positive)&(~c1)&(~c2))
    result=torch.empty(v.shape[:-1]+(4,),device=v.device,dtype=torch.float32)
    for i,mask in enumerate(masks):
        m=r[mask];aa=a[mask];bb=b[mask];cc=c[mask]
        if i==0:
            s=(aa+bb+cc+1).clamp_min(1e-8).sqrt()*2
            q=torch.stack((.25*s,(m[...,2,1]-m[...,1,2])/s,(m[...,0,2]-m[...,2,0])/s,(m[...,1,0]-m[...,0,1])/s),-1)
        elif i==1:
            s=(1+aa-bb-cc).clamp_min(1e-8).sqrt()*2
            q=torch.stack(((m[...,2,1]-m[...,1,2])/s,.25*s,(m[...,0,1]+m[...,1,0])/s,(m[...,0,2]+m[...,2,0])/s),-1)
        elif i==2:
            s=(1+bb-aa-cc).clamp_min(1e-8).sqrt()*2
            q=torch.stack(((m[...,0,2]-m[...,2,0])/s,(m[...,0,1]+m[...,1,0])/s,.25*s,(m[...,1,2]+m[...,2,1])/s),-1)
        else:
            s=(1+cc-aa-bb).clamp_min(1e-8).sqrt()*2
            q=torch.stack(((m[...,1,0]-m[...,0,1])/s,(m[...,0,2]+m[...,2,0])/s,(m[...,1,2]+m[...,2,1])/s,.25*s),-1)
        result[mask]=q/q.norm(dim=-1,keepdim=True).clamp_min(1e-8)
    return result


def encode_ee(physical):
    return torch.cat([torch.cat((physical[...,s:s+3],
          quaternion_to_rotation6d(physical[...,s+3:s+7]),physical[...,s+7:s+8]),-1) for s in (0,8)],-1)


def decode_ee(native):
    return torch.cat([torch.cat((native[...,s:s+3],
          rotation6d_to_quaternion(native[...,s+3:s+9]),native[...,s+9:s+10]),-1) for s in (0,10)],-1)


def native_imports():
    sys.path[:0]=[str(DATA/'envs/v6_12_native'),str(SOURCE)]
    from xvla.models.modeling_xvla import XVLA
    from xvla.models.configuration_xvla import XVLAConfig
    from xvla.models.processing_xvla import XVLAProcessor
    from transformers import CLIPImageProcessor,BartTokenizerFast
    return XVLA,XVLAConfig,XVLAProcessor,CLIPImageProcessor,BartTokenizerFast


class XVLABranch:
    def __init__(self,origin,eval_root):
        Model,Config,Processor,ImageProcessor,Tokenizer=native_imports()
        from safetensors.torch import load_model
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        config=Config.from_pretrained(eval_root,local_files_only=True)
        assert config.action_mode=='ee6d' and config.num_actions==30
        self.policy=Model(config)
        path=Path(eval_root) if origin=='eval' else BASE
        missing,unexpected=load_model(self.policy,str(path/'model.safetensors'),strict=True,device='cpu')
        assert not missing and not unexpected
        self.policy=self.policy.float().to('cuda:0')
        # The native initial freeze stage trains exactly these parameter groups.
        # Few-shot adaptation keeps that stage for all 512 updates on both sides.
        for name,p in self.policy.named_parameters():
            p.requires_grad_(name.startswith(('transformer.soft_prompt_hub.',
                'transformer.action_decoder.','transformer.action_encoder.')))
        self.trainable={n:p for n,p in self.policy.named_parameters() if p.requires_grad}
        assert self.trainable
        self.snapshot={n:p.detach().to('cpu',copy=True).pin_memory() for n,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.processor=Processor(ImageProcessor.from_pretrained(BASE,local_files_only=True),
                                 Tokenizer.from_pretrained(BASE,local_files_only=True))
        self.config=config;self.origin=origin;self.init_path=path
        self.horizon=30;self.action_width=16;self.action_mode='ee'
        self.action_contract_id='arx_x5_ee16_wxyz_25Hz_physical'
        self.reset()

    def reset(self):
        with torch.no_grad():
            for n,p in self.trainable.items():p.copy_(self.snapshot[n],non_blocking=True)
        torch.cuda.synchronize()
        torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=torch.optim.AdamW(list(self.trainable.values()),lr=1e-4,weight_decay=0.,betas=(.9,.95))
        assert not self.optimizer.state

    def batch(self,samples,training):
        from PIL import Image
        images=[[Image.fromarray(s['decoded_images']['cam_head'].permute(1,2,0).contiguous().numpy())] for s in samples]
        out=self.processor(images=images,language_instruction=[s['metadata']['instruction'] for s in samples])
        out={k:v.to('cuda:0',non_blocking=True) for k,v in out.items()}
        out['domain_id']=torch.zeros(len(samples),device='cuda:0',dtype=torch.long)
        out['proprio']=encode_ee(torch.stack([s['states']['ee'] for s in samples]).to('cuda:0'))
        if training:out['action']=encode_ee(torch.stack([s['actions']['ee'][:30] for s in samples]).to('cuda:0'))
        return out

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.policy.eval()
        if seeds is None:seeds=[seed+i for i in range(len(batch['proprio']))]
        # Native generation uses one random Gaussian chunk per window.  A
        # one-window call keeps that seed independent of batching and task order.
        values=[]
        for i,s in enumerate(seeds):
            torch.manual_seed(int(s));torch.cuda.manual_seed_all(int(s))
            native=self.policy.generate_actions(**{k:v[i:i+1] for k,v in batch.items()},steps=10)
            values.append(decode_ee(native).float())
        return torch.cat(values,0)
