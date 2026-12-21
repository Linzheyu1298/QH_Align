"""Pinned native H-RDT finetune initialization and complete flow generation."""
from contextlib import contextmanager
import functools
import json
import os
from pathlib import Path
import socket
import sys
import torch
import torch.nn.functional as F
from . import CACHE, ROOT
from .control import reservation
from ..supplement.readout import pool

CODE = CACHE/'code/XPolicyLab/policy/H_RDT/H_RDT'
RECIPE = CODE.parent/'data/RoboDojo-cotrain-arx_x5-3500-joint/hrdt_finetune_xpolicy.yaml'
BASE = CACHE/'models/hrdt/checkpoints/pretrain-0618/checkpoint-500000/pytorch_model.bin'
INIT = CACHE/'models/hrdt_native_init_arx14_bf16.pt'


def positions(width, modalities):
    """CUDA float64 port of the native multimodal summed sin/cos formula."""
    import math
    def one(n):
        omega = torch.pow(10000., -torch.arange(width//2, device='cuda', dtype=torch.float64)/(width/2))
        value = torch.arange(n, device='cuda', dtype=torch.float64)[:,None]*omega[None]
        return torch.cat((value.sin(), value.cos()), -1)
    result = []
    for i,(name,length) in enumerate(modalities):
        if isinstance(length,(tuple,list)):
            shape=tuple(abs(j) for j in length)
            value=torch.zeros(shape+(width,), device='cuda', dtype=torch.float64)
            for axis,n in enumerate(length):
                if n>1:
                    sizes=[1]*len(shape)+[width];sizes[axis]=n
                    value+=one(n).reshape(sizes)
            value=value.reshape(-1,width)
        else:
            value=one(length) if length>1 else torch.zeros((abs(length),width),device='cuda',dtype=torch.float64)
        if len(modalities)>1:value=value+one(len(modalities))[i]
        result.append(value)
    return torch.cat(result).float()


def native_initialization(module):
    def basic(m):
        if isinstance(m,torch.nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:torch.nn.init.constant_(m.bias,0)
    module.apply(basic)
    with torch.no_grad():
        for name,config in [('x_pos_emb',module.x_pos_emb_config),('lang_pos_emb',module.lang_pos_emb_config),('img_pos_emb',module.img_pos_emb_config)]:
            getattr(module,name).copy_(positions(module.hidden_size,config)[None])
        torch.nn.init.normal_(module.t_embedder.mlp[0].weight,std=.02)
        torch.nn.init.normal_(module.t_embedder.mlp[2].weight,std=.02)
        for block in module.blocks:
            torch.nn.init.constant_(block.adaLN_modulation[-1].weight,0)
            torch.nn.init.constant_(block.adaLN_modulation[-1].bias,0)
        for component in (module.action_decoder.adaLN_modulation[-1],module.action_decoder.ffn.fc2):
            torch.nn.init.constant_(component.weight,0);torch.nn.init.constant_(component.bias,0)
    module.to(module.dtype)


class Reader:
    def __init__(self,adapter):self.adapter=adapter;self.handles=[];self.prefix_calls=0;self.records={}
    @contextmanager
    def capture(self,batch,instructions):
        self.records={};self.prefix_calls=0;values={}
        def image(module,args,out):values['image']=out;self.prefix_calls+=1
        def text(module,args,out):values['text']=out
        self.handles=[self.adapter.policy.img_adapter.register_forward_hook(image),self.adapter.policy.lang_adapter.register_forward_hook(text)]
        try:
            yield
            tokens=torch.cat((values['image'],values['text']),1)
            image_mask=torch.ones(values['image'].shape[:2],device='cuda',dtype=torch.bool)
            for name,mask in [('native_prefix',batch['lang_attn_mask']),('image_task_span',batch['strict_text_mask'])]:
                self.records['native_observation_condition',name]=pool(tokens,torch.cat((image_mask,mask),1))
        finally:
            for handle in self.handles:handle.remove()
            self.handles=[]


class Branch:
    nominal_lrs=[1e-4]
    alignment_readout='native_observation_condition'
    readout_family='native_frozen_DINOv2_SigLIP_T5_and_condition_adaptors'
    def __init__(self,bench):
        if bench!='robodojo':raise ValueError('H-RDT target codec and label admitted for RoboDojo only')
        sys.path.insert(0,str(CACHE/'runtime/rdt_deps'));sys.path.insert(0,str(CODE));sys.path.insert(0,str(CODE/'models'))
        import yaml
        import timm
        import safetensors.torch as safe
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP,MixedPrecision
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        import torch.distributed as dist
        from models.hrdt_runner import HRDTRunner
        from models.hrdt.model import HRDT
        from models.hrdt.blocks import HRDTBlock
        from models.encoder.dinosiglip_vit import DinoSigLIPViTBackbone
        cfg=yaml.safe_load(RECIPE.read_text());self.config=cfg
        original=timm.create_model;load_file=safe.load_file
        def local_vision(name,*args,**kwargs):
            filename='open_clip_model.safetensors' if 'siglip' in name else 'model.safetensors'
            path=CACHE/'models/hrdt/bak/dino-siglip'/name/filename
            if not path.exists():raise RuntimeError(('H-RDT canonical vision file',path))
            kwargs['pretrained_cfg_overlay']=dict(file=str(path))
            return original(name,*args,**kwargs)
        def cuda_file(*args,**kwargs):kwargs['device']='cuda';return load_file(*args,**kwargs)
        timm.create_model=local_vision;safe.load_file=cuda_file
        try:
            with torch.device('cuda'):
                self.vision=DinoSigLIPViTBackbone('dino-siglip','letterbox',default_image_size=384)
        finally:timm.create_model=original;safe.load_file=load_file
        self.vision.to(dtype=torch.bfloat16).eval().requires_grad_(False)
        original_init=HRDT.initialize_weights;HRDT.initialize_weights=native_initialization
        try:
            with torch.device('cuda'):
                self.policy=HRDTRunner(state_dim=14,action_dim=14,pred_horizon=16,config=cfg['model'],
                    act_pos_emb_config=[('state',1),('action',16)],
                    img_pos_emb_config=[('image',(1,3,-self.vision.num_patches))],
                    lang_pos_emb_config=[('language',-1024)],max_img_len=3*self.vision.num_patches,max_lang_len=1024,
                    training_mode='lang',mode='finetune',pretrained_backbone_path=None,dtype=torch.bfloat16)
        finally:HRDT.initialize_weights=original_init
        state=torch.load(BASE,map_location='cpu',mmap=True,weights_only=False)
        state=state.get('state_dict',state.get('model',state));backbone={};excluded=[]
        current=self.policy.state_dict()
        for name,value in state.items():
            if any(pattern in name for pattern in ('st_adaptor','act_adaptor','action_encoder','final_layer','action_decoder')) or name=='model.img_pos_emb' and value.shape!=current[name].shape:
                excluded.append(name)
            else:backbone[name]=value
        loaded=self.policy.load_state_dict(backbone,strict=False)
        allowed_unused={f'video_adapter.{layer}.{field}' for layer in (0,2) for field in ('weight','bias')}
        if set(loaded.unexpected_keys)-allowed_unused:
            raise RuntimeError(('H-RDT unexpected native backbone keys',loaded.unexpected_keys))
        unused_pretraining=list(loaded.unexpected_keys)
        fresh=list(loaded.missing_keys)
        if any(not (name=='model.img_pos_emb' or any(pattern in name for pattern in ('st_adaptor','act_adaptor','action_encoder','final_layer','action_decoder'))) for name in fresh):
            raise RuntimeError(('H-RDT missing native backbone parameters',fresh))
        if INIT.exists():
            exact=torch.load(INIT,map_location='cuda',weights_only=False)
            if set(exact)!=set(fresh):raise RuntimeError('H-RDT persistent native initialization identity')
            self.policy.load_state_dict(exact,strict=False)
        else:
            exact={name:current[name].detach().cpu().clone() for name in fresh};size=sum(v.numel()*v.element_size() for v in exact.values())
            tmp=INIT.with_suffix('.writing')
            with reservation('hrdt_exact_native_fresh_components',size+(16<<20),paths=[tmp]):
                torch.serialization.set_crc32_options(False);torch.save(exact,tmp);os.replace(tmp,INIT)
            
        backbone_count=len(backbone)
        del state,backbone,exact,current
        # One native microbatch has17 action/state tokens. Per-block BF16
        # operand lifetimes keep the full FP32 master/moment scope in40GiB;
        # ordinary activation storage avoids nested-checkpoint FSDP reentry.
        self.policy.gradient_checkpointing_enable(False);self.policy.float()
        self._owns_group=not dist.is_initialized()
        if self._owns_group:
            sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
            dist.init_process_group('nccl',init_method=f'tcp://127.0.0.1:{port}',rank=0,world_size=1)
        class Dispatch(torch.nn.Module):
            def __init__(self,native):super().__init__();self.native=native
            def forward(self,batch,training=False):
                inputs={k:v for k,v in batch.items() if k!='strict_text_mask'}
                if training:
                    # Match the original Accelerate BF16 training wrapper:
                    # eligible network operands are BF16, native MSE is FP32.
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        return self.native.compute_loss(**inputs)['loss']
                return self.native.predict_action(**inputs)
        self.execution=FSDP(Dispatch(self.policy),auto_wrap_policy=functools.partial(transformer_auto_wrap_policy,transformer_layer_cls={HRDTBlock}),
            mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=torch.bfloat16),
            use_orig_params=True,device_id=torch.cuda.current_device())
        self.trainable={name:p for name,p in self.policy.named_parameters() if p.requires_grad}
        self.snapshot={name:p.detach().cpu().clone().pin_memory() for name,p in self.trainable.items()}
        self.original_rng=dict(cpu=torch.get_rng_state().clone(),cuda=torch.cuda.get_rng_state().clone())
        self.stats_payload=CODE/'datasets/xpolicylab/stats.json';stats=json.loads(self.stats_payload.read_text())['xpolicylab']
        self.low=torch.tensor(stats['q01'],device='cuda');self.high=torch.tensor(stats['q99'],device='cuda');self.scale=(self.high-self.low).clamp_min(1e-6)
        self.scale=torch.where(self.high-self.low<1e-6,1.,self.high-self.low)
        self.horizon=16;self.action_mode='joint';self.action_width=14;self.model_id=24;self.init_path=BASE
        self.action_contract_id='ARX_joint14_absolute_fixed_HRDT_quantiles';self.reader=Reader(self)
        self.initialization=dict(backend='original H-RDT runner/transformer/vision encoder',source=str(CODE),source_revision='128e626278ef753fa8a86b16e3425a6359388b4c',
            init_scope='released pretrained backbone plus original native fresh target action encoders/decoder and changed image position embedding',
            exact_fresh_initialization=str(INIT),source_checkpoint=str(BASE),backbone_loaded_keys=backbone_count,
            native_excluded_checkpoint_keys=excluded,native_fresh_keys=fresh,native_horizon=16,NFE=5,H_width=8704,
            native_unused_pretraining_keys=unused_pretraining,
            unused_component_scope='pretraining video adaptor is unused by the language-only finetune runner',
            actual_trainable_parameters=sum(p.numel() for p in self.trainable.values()),frozen_vision_parameters=sum(p.numel() for p in self.vision.parameters()),
            nominal_optimizer='AdamW1e-4 beta.9/.999 eps1e-8 decay.01 clip1; source ZeRO FP32 master role supplied by one-card FSDP',
            image='native DINO/SigLIP second-last patch tokens; head/right-wrist/left-wrist; CUDA letterbox and branch-specific bicubic resize/normalization',
            text='Google T5 BF16 instruction cache',
            augmentation='default image_aug=False',
            time_sampler='native Uniform(0,.999) distribution constructed and evaluated on CUDA; source sampler distribution unchanged',
            memory_backend='single-GPU per-block FSDP, FP32 masters/moments, BF16 operands, microbatch 1 / effective 8',
            training_arithmetic='native BF16 AMP wrapper; original F.mse_loss evaluated in FP32; native inference remains BF16 without additional autocast',
            normalization=str(self.stats_payload),CPU_optimizer_offload=False,readout_family=self.readout_family)
        self.reset()
    def encode(self,value):return (value.clamp(self.low,self.high)-self.low)/self.scale*2-1
    def decode(self,value):return (value.float().clamp(-1,1)+1)/2*self.scale+self.low
    def reset(self):
        self.optimizer=None
        with torch.no_grad():
            for name,p in self.trainable.items():p.copy_(self.snapshot[name],non_blocking=True);p.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=torch.optim.AdamW(list(self.trainable.values()),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01,fused=True)
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,lambda _:1.)
    def images(self,item):
        from torchvision.transforms.functional import resize
        from torchvision.transforms import InterpolationMode
        branches={}
        for branch in ('dino','siglip'):
            cfg=getattr(self.vision,branch+'_data_cfg');mean=torch.tensor(cfg['mean'],device='cuda');std=torch.tensor(cfg['std'],device='cuda')
            frames=[]
            for camera in ('cam_head','cam_right_wrist','cam_left_wrist'):
                value=item['decoded_images'][camera].cuda();h,w=value.shape[-2:];size=max(h,w)
                image=(mean*255).to(torch.uint8)[:,None,None].expand(3,size,size).clone()
                image[:,(size-h)//2:(size-h)//2+h,(size-w)//2:(size-w)//2+w]=value
                image=resize(image,[384,384],InterpolationMode.BICUBIC,antialias=True).float()/255
                frames.append((image-mean[:,None,None])/std[:,None,None])
            branches[branch]=torch.stack(frames).to(torch.bfloat16)
        with torch.no_grad():values=self.vision(branches)
        return values.reshape(1,-1,2176).detach()
    def batch(self,items,training):
        if len(items)!=1:return [self.batch([item],training) for item in items]
        item=items[0]
        from native_backends.v6_12.generation_target.text import encode
        text=encode(item['metadata']['instruction'])
        mask=text['attention_mask'].bool();strict=mask.clone();strict[:,-1]=False
        out=dict(state_tokens=self.encode(item['states']['joint'].cuda())[None,None].to(torch.bfloat16),
                 image_tokens=self.images(item),lang_tokens=text['embedding'].to(torch.bfloat16),lang_attn_mask=mask,strict_text_mask=strict)
        if training:out['action_gt']=self.encode(item['actions']['joint'][:16].cuda())[None].to(torch.bfloat16)
        return out
    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.execution.eval();s=int((seeds or [seed])[0]);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
        return self.decode(self.execution(batch,training=False))
    def close(self):
        import torch.distributed as dist
        if self._owns_group and dist.is_initialized():dist.destroy_process_group()


class Capture:
    prediction_type='forward_time_flow_derivative'
    def __init__(self,adapter,mid):self.adapter=adapter;self.mid=mid;self.core=adapter.policy;self.horizon=16;self.effective_width=14
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.calls=0;self.solver_witnesses=[];current={}
        def action(module,args):current['x']=args[0].detach().clone()
        def hidden(module,args):current['H']=args[0][:,-16:].detach().clone()
        handles=[self.core.action_encoder.action_adaptor.register_forward_pre_hook(action),self.core.model.action_decoder.ffn.fc2.register_forward_pre_hook(hidden)]
        original=self.core.model.forward
        def forward(x,t,*args,**kwargs):
            actual=current['x'].clone()
            if not self.noises:self.noises=[actual.clone()]
            if self.nodes:
                prev=self.nodes[-1];expected=prev['Y']*(1/self.core.num_inference_timesteps)+prev['x']
                error=(actual-expected).abs().max()
                if float(error)!=0:raise RuntimeError('H-RDT actual native Euler step witness')
                self.solver_witnesses.append(dict(g=prev['g'],max_abs=float(error),passed=True))
            result=original(x,t,*args,**kwargs)
            self.nodes.append(dict(g=self.calls,t=t.detach().clone(),x=actual,H=current['H'],Y=result.detach().clone()))
            self.calls+=1;return result
        self.core.model.forward=forward
        try:
            yield
            if self.calls!=5 or len(self.noises)!=1:raise RuntimeError('H-RDT full native NFE and noise identity')
            self.values={'pre_call0':self.nodes[0]['H']}
        finally:
            self.core.model.forward=original
            for handle in handles:handle.remove()
    def selected(self):return [self.nodes[g] for g in (0,2,4)]
    def clean_estimate(self,node):return node['x'].float()+(1-node['t'].float().reshape(-1)[0])*node['Y'].float()
    def native_to_physical(self,U,item):return self.adapter.decode(U)
    def expert_native(self,item):return self.adapter.encode(item['actions']['joint'][:16].cuda())
    def oracle_checks(self):
        import inspect
        rows=[]
        for dtype in (torch.float32,torch.bfloat16):
            a=torch.randn((2,16,14),device='cuda',dtype=dtype);q=torch.randn_like(a);t=torch.rand((2,1,1),device='cuda',dtype=dtype)*.999
            x=(a*t+q*(1-t)).to(dtype);y=a-q;U=x.float()+(1-t.float())*y.float()
            rel=(U-a.float()).norm()/a.float().norm();tol=1e-5 if dtype==torch.float32 else .025
            if float(rel)>tol:raise RuntimeError('H-RDT native flow conversion oracle')
            rows.append(dict(model_id=24,dtype=str(dtype),native_shape=[2,16,14],relative_L2=float(rel),max_abs=float((U-a.float()).abs().max()),tolerance_relative_L2=tol,
                passed=True,actual_native_training_function=inspect.getsourcefile(self.core.compute_loss),
                training_interpolation='(action_gt*t + noise*(1-t)).to(image_dtype)',training_target='action_gt-noise'))
        return rows
    def generation_contract(self):
        return dict(model_id=24,native_class=type(self.core).__module__+'.'+type(self.core).__name__,
            actual_call_file=str(CODE/'models/hrdt_runner.py'),actual_call_function='original HRDTRunner.predict_action and HRDT.forward',
            training_source_file=str(CODE/'models/hrdt_runner.py'),training_source_function='HRDTRunner.compute_loss',
            source_checkpoint=str(BASE),native_horizon=16,NFE=5,H_width=8704,native_action_channels=14,effective_channels=list(range(14)),padding_channels=[],
            H_module='model.action_decoder.ffn.fc2 input',H_position='after native LayerNorm, timestep modulation and first MLP/SiLU; original state slot excluded',
            scheduler='original five-step ascending-time Euler; no horizon/NFE reduction',prediction_type=self.prediction_type,
            training_path='x=t*a+(1-t)*epsilon; target=a-epsilon',time_direction='noise0_to_clean1',alpha='t',sigma='1-t',alpha_dot=1.,sigma_dot=-1.,U_formula='x+(1-t)*Y',
            normalization='published RoboDojo q01/q99 clip and affine mapping; fixed for every state',native_unit='normalized absolute joint14',physical_unit='native absolute joint14 and grippers',
            solver_consumes='native flow derivative, BF16 Euler accumulator; final physical decoder clips normalized command to[-1,1]',
            init_scope=self.adapter.initialization['init_scope'],exact_fresh_initialization=str(INIT),
            acceptance_status='native_capture',code_revision='generation_target.HRDT.native1')
