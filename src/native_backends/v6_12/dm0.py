"""Full pinned DM0 with the published RoboDojo 32-channel action codec."""
from __future__ import annotations
import json,os,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from .common import DATA,ROOT,DELIVERY
from .lora import LinearLowRank

OLD=DATA/'foundation'
SOURCE=ROOT/'sources/XPolicyLab/policy/Dexbotic_DM0/dexbotic'
BASE=OLD/'assets/weights/m13'
PROJECTIONS=('action_in_proj','action_out_proj','action_time_mlp_in','action_time_mlp_out')


def native_imports():
    os.environ.update(USE_TF='0',USE_FLAX='0')
    sys.path[:0]=[str(OLD/'runtime/dm0_deps'),str(OLD/'runtime/intern_a1_deps'),str(SOURCE)]
    from dexbotic.model.dm0.dm0_arch import DM0Config,DM0ForCausalLM
    from transformers import AutoTokenizer
    return DM0Config,DM0ForCausalLM,AutoTokenizer


def quaternion_to_axis_angle(value):
    # Same float64 quaternion -> float32 matrix -> float32 axis/angle path as
    # the published pack_dm0_state. Its near-pi degeneracy is retained.
    q=value.double();norm=q.norm(dim=-1,keepdim=True)
    identity=torch.zeros_like(q);identity[...,0]=1
    q=torch.where(norm<1e-12,identity,q/norm.clamp_min(1e-12))
    w,x,y,z=q.unbind(-1)
    r=torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).float().unflatten(-1,(3,3))
    theta=(((r.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1)).acos()
    axis=torch.stack((r[...,2,1]-r[...,1,2],r[...,0,2]-r[...,2,0],r[...,1,0]-r[...,0,1]),-1)
    norm=axis.norm(dim=-1,keepdim=True)
    return torch.where((theta<=1e-6)[...,None]|(norm<1e-12),torch.zeros_like(axis),axis/norm.clamp_min(1e-12)*theta[...,None])


def axis_angle_to_quaternion(value):
    v=value.double();theta=v.norm(dim=-1,keepdim=True)
    # torch.sinc uses sin(pi*x)/(pi*x), including its exact zero limit.
    q=torch.cat(((theta/2).cos(),v*(.5*torch.sinc(theta/(2*torch.pi)))),-1)
    return q.float()


def pack(joint,ee):
    assert joint.shape[:-1]==ee.shape[:-1] and joint.shape[-1]==14 and ee.shape[-1]==16
    out=torch.zeros(joint.shape[:-1]+(32,),device=joint.device,dtype=torch.float32)
    for j,e,d in ((0,0,0),(7,8,14)):
        out[...,d:d+7]=joint[...,j:j+7]
        out[...,d+7:d+10]=ee[...,e:e+3]
        out[...,d+10:d+13]=quaternion_to_axis_angle(ee[...,e+3:e+7])
    return out


def unpack_ee(value):
    return torch.cat([torch.cat((value[...,d+7:d+10],axis_angle_to_quaternion(value[...,d+10:d+13]),
        value[...,d+6:d+7]),-1) for d in (0,14)],-1)


def add_low_rank(policy,rank=32,alpha=16):
    """Retain the full native expert; fit low-rank attention/MLP and projections."""
    policy.requires_grad_(False);installed=[]
    for name,child in list(policy.model.action_expert.model.named_modules()):
        if type(child) is not torch.nn.Linear:continue
        parent,_,leaf=name.rpartition('.')
        owner=policy.model.action_expert.model.get_submodule(parent) if parent else policy.model.action_expert.model
        setattr(owner,leaf,LinearLowRank(child,rank,alpha));installed.append(name)
    for name in PROJECTIONS:getattr(policy.model,name).requires_grad_(True)
    assert installed
    return dict(rank=rank,alpha=alpha,installed_modules=installed,full_native_projections=list(PROJECTIONS),
        initial_low_rank_output='exact zero',frozen='complete native vision and language backbone; complete immutable native action-expert weights',
        trainable_parameters=sum(p.numel() for p in policy.parameters() if p.requires_grad))


def load_policy(origin,eval_root,device='cpu'):
    Config,Model,Tokenizer=native_imports()
    from transformers.modeling_utils import no_init_weights
    from safetensors.torch import load_model
    config=Config.from_pretrained(eval_root,local_files_only=True)
    assert config.action_dim==32 and config.chunk_size==50
    # Base and eval checkpoints share 961 keys/shapes; use the target config for both.
    with no_init_weights():policy=Model(config)
    path=BASE if origin=='base' else Path(eval_root)
    missing,unexpected=load_model(policy,str(path/'model.safetensors'),strict=True,device='cpu')
    assert not missing and not unexpected
    policy.to(device)
    tokenizer=Tokenizer.from_pretrained(BASE,use_fast=False,local_files_only=True)
    tokenizer.model_max_length=100;tokenizer.padding_side='right'
    if tokenizer.pad_token_id is None:tokenizer.pad_token_id=tokenizer.eos_token_id
    return policy,config,tokenizer,path


class DM0Branch:
    def __init__(self,origin,eval_root,microbatch=1,enable_eval_graph=False):
        assert microbatch in (1,2,4,8)
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.policy,self.config,self.tokenizer,self.init_path=load_policy(origin,eval_root,'cuda:0')
        self.low_rank=add_low_rank(self.policy)
        self.origin=origin;self.microbatch=microbatch;self.horizon=50;self.action_width=16;self.action_mode='ee'
        self.eval_graph_enabled=bool(enable_eval_graph);self.eval_graph=None;self.eval_graph_profile=None
        self.runtime_cache_reservation_bytes=(128<<20) if self.eval_graph_enabled else 0
        self._eval_graph_runtime_recorded=False;self._eval_graph_fallback_recorded=False
        self.action_contract_id='arx_x5_ee16_wxyz_25Hz_physical'
        self.trainable={n:p for n,p in self.policy.named_parameters() if p.requires_grad}
        self.snapshot={n:p.detach().to('cpu',copy=True).pin_memory() for n,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.raw_stats=json.loads((Path(eval_root)/'norm_stats.json').read_text())
        self.stats={k:{n:torch.tensor(v,device='cuda:0',dtype=torch.float64) for n,v in values.items()}
            for k,values in self.raw_stats.items() if k in ('state','action')}
        self.delta_mask=torch.ones(32,device='cuda:0',dtype=torch.float64);self.delta_mask[[6,20]]=0
        self.initialization={'source':str(SOURCE),'target_stats':self.raw_stats,
            'native_action_layout':'per arm: joint6, absolute gripper, xyz3, axis-angle3, zero1; arm bases0/14; trailing4 zero',
            'action_encoding':'all native channels delta to window-start packed state except grippers6/20; published quantiles min/max plus1e-6',
            'physical_decoding':'native absolute packed EE xyz, quaternion wxyz and gripper16; full50 source-aligned steps',
            'views':['cam_head','cam_left_wrist','cam_right_wrist'],'resolution':728,
            'optimizer':'RoboDojo AdamW lr5e-5, betas0.9/0.95, epsilon1e-8, weight_decay1e-10; native1000-step linear warmup',
            'objective':'unmodified native DM0ForCausalLM.forward flow matching on all32 native channels',
            'adaptation':self.low_rank,'microbatch':microbatch,'cumulative_windows_per_update':8,
            'precision':'native mixed BF16/FP32 tensors; FP32 low-rank parameters; FP32 saved physical predictions',
            'native_action_contract_id':'dm0_packed32_normalized_origin_relative_25Hz'}
        self.native_action_contract_id=self.initialization['native_action_contract_id']
        self.native_dimension_mask=[i not in (13,27,28,29,30,31) for i in range(32)]
        from dexbotic.tokenization.process import DM0Tokenization
        self.tokenization=DM0Tokenization(self.tokenizer);self.token_cache={}
        pass
        self.reset()

    def reset(self):
        self.optimizer=None
        with torch.no_grad():
            for name,p in self.trainable.items():p.copy_(self.snapshot[name],non_blocking=True);p.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=torch.optim.AdamW(list(self.trainable.values()),lr=5e-5,betas=(.9,.95),eps=1e-8,weight_decay=1e-10)
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,lambda step:min(1.,step/1000))
        assert not self.optimizer.state

    def normalize(self,value,key):
        s=self.stats[key]
        return ((value.double()-s['min'])/(s['max']-s['min']+1e-6)*2-1).float()

    def decode(self,value,state):
        s=self.stats['action']
        delta=(value.double()+1)/2*(s['max']-s['min']+1e-6)+s['min']
        absolute=(delta+state.double()[:,None]*self.delta_mask).float()
        return unpack_ee(absolute).float()

    def batch(self,samples,training):
        from PIL import Image
        images=[];ids=[];masks=[]
        from native_backends.v6_11.dm0 import image
        for sample in samples:
            prompt=sample['metadata']['instruction']
            if prompt not in self.token_cache:
                tokens=self.tokenization([{'from':'human','value':prompt}])['input_ids'].tolist()
                self.token_cache[prompt]=tokens
            tokens=self.token_cache[prompt];ids.append(tokens);masks.append([i!=self.tokenizer.pad_token_id for i in tokens])
            if training:
                views=[]
                for i,camera in enumerate(('cam_head','cam_left_wrist','cam_right_wrist')):
                    raw=sample['decoded_images'][camera].to('cuda:0');_,h,w=raw.shape;side=max(h,w)
                    # Native PreprocessRGB mean padding precedes its pixel
                    # augmentation; the latter sees an already square image.
                    raw=F.pad(raw,((side-w)//2,(side-w+1)//2,(side-h)//2,(side-h+1)//2),value=127)
                    views.append(image(raw,True,i==0))
                images.append(torch.stack(views))
            else:
                native_images=[Image.fromarray(sample['decoded_images'][camera].permute(1,2,0).contiguous().numpy())
                    for camera in ('cam_head','cam_left_wrist','cam_right_wrist')]
                images.append(self.policy.process_images(native_images).to('cuda:0'))
        state=pack(torch.stack([s['states']['joint'] for s in samples]).to('cuda:0'),
            torch.stack([s['states']['ee'] for s in samples]).to('cuda:0'))
        out={'input_ids':torch.tensor(ids,device='cuda:0',dtype=torch.long),
            'attention_mask':torch.tensor(masks,device='cuda:0',dtype=torch.bool),
            'images':torch.stack(images).to(next(self.policy.parameters()).dtype),
            'image_masks':torch.ones((len(samples),3),device='cuda:0',dtype=torch.bool),
            'states':self.normalize(state,'state'),'packed_physical_state':state}
        if training:
            action=pack(torch.stack([s['actions']['joint'][:50] for s in samples]).to('cuda:0'),
                torch.stack([s['actions']['ee'][:50] for s in samples]).to('cuda:0'))
            relative=action.double()-state.double()[:,None]*self.delta_mask
            out['actions']=self.normalize(relative,'action')
        return out

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.policy.eval();count=len(batch['states'])
        if seeds is None:seeds=[seed+i for i in range(count)]
        values=[]
        for i,seed in enumerate(seeds):
            torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
            current={k:v[i:i+1] for k,v in batch.items() if k!='packed_physical_state'}
            with torch.autocast('cuda',dtype=torch.bfloat16):value=self.policy.inference_action(**current,diffusion_steps=10)
            values.append(value.float())
        native=torch.cat(values,0);self.last_native_chunk=native
        return self.decode(native,batch['packed_physical_state'])

    def close(self):
        if self.eval_graph is not None:self.eval_graph.close()
