"""Native XR-1 network, fixed published Dojo codec, CUDA tensor processing."""
from contextlib import contextmanager
import importlib
import inspect
from pathlib import Path
import sys
import types
import random
from . import CACHE,ROOT

CODE=CACHE/'code/XPolicyLab/policy/Xiaomi_Robotics_1/xiaomi_robotics_1/xr1'
DEPS=CACHE/'runtime/xr1_deps'
PROCESSOR=CACHE/'models/qwen4_processor'
WEIGHTS=CACHE/'models/xr1/model_states.pt'
EFFECTIVE=list(range(7))+list(range(8,15))

def native_imports():
    sys.path.insert(0,str(DEPS))
    from mmengine import Registry
    # Load only the robot network without Lightning orchestration.
    for name,rel in [('mibot',''),('mibot.models','models'),('mibot.models.VLA','models/VLA'),('mibot.models.VLM','models/VLM'),('mibot.utils','utils')]:
        if name not in sys.modules:
            mod=types.ModuleType(name);mod.__path__=[str(CODE/'mibot'/rel)];sys.modules[name]=mod
    if not hasattr(sys.modules['mibot.models'],'MIMODEL'):
        sys.modules['mibot.models'].MIMODEL=Registry('MIMODEL')
    return importlib.import_module('mibot.models.VLA.xr1')

def load(device='cuda:0',*,expected_weight_bytes=10_226_684_862,weight_revision='ee21d524b5c52ac961d941e1bc7d6d92836c3d5e',fixed_config=None):
    import torch
    module=native_imports()
    if WEIGHTS.stat().st_size!=expected_weight_bytes:raise RuntimeError('XR1 complete weight file required')
    config_cls=module.Qwen3VLConfig;native_config=config_cls.from_pretrained
    native_build=module.Qwen3VLForConditionalGeneration._from_config
    config_cls.from_pretrained=lambda *args,**kwargs:native_config(PROCESSOR,local_files_only=True)
    def build(config,**kwargs):
        # Record the available attention backend.
        kwargs['attn_implementation']='sdpa'
        return native_build(config,**kwargs)
    module.Qwen3VLForConditionalGeneration._from_config=build
    try:
        with torch.device(device):model=module.xr1()
    finally:
        config_cls.from_pretrained=native_config;module.Qwen3VLForConditionalGeneration._from_config=native_build
    package=torch.load(WEIGHTS,map_location='cpu',weights_only=False,mmap=True)
    original=package['module'];state={k.removeprefix('model.'):v for k,v in original.items()}
    if len(state)!=len(original):raise RuntimeError('XR1 source key collision')
    info=model.load_state_dict(state,strict=True)
    if info.missing_keys or info.unexpected_keys:raise RuntimeError('XR1 incomplete native restoration')
    import yaml
    fixed_config=Path(fixed_config) if fixed_config else CODE/'configs/data/robodojo_all_arx_x5.yaml'
    fixed=yaml.safe_load(fixed_config.read_text())['data']['params']['train_datasets']
    stats={name:torch.tensor(fixed[name],device=device,dtype=torch.float32) for name in ('mean','std','q01','q99')}
    return model.eval(),stats,dict(source=str(CODE),weight_path=str(WEIGHTS),native_file=inspect.getsourcefile(module.xr1),
        source_revision='128e626278ef753fa8a86b16e3425a6359388b4c',weight_revision=weight_revision,
        actual_attention_backend='native custom Qwen3VL SDPA; FlashAttention2 unavailable in shared Torch runtime',
        native_optimizer_recipe='FusedAdam, beta0.9/0.95 eps1e-8, decay0.1/0 for bias/norm; schedule maximum nominal1e-5',
        all_checkpoint_keys_loaded=True,loaded_tensors=len(state),parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        frozen_scope='original input embedding only',native_horizon=30,NFE=5,native_channels=60,effective_channels=EFFECTIVE,
        fixed_statistics_source=str(fixed_config),statistics_fit_on_current_holdout=False)

def processor():
    native_imports()
    from transformers import AutoProcessor
    from mibot.models.VLM.qwen3vl import SCORE_ID,STATE_ID,ACTION_START_ID
    tokens={'score':'<score>','state':'<state>'};tokens.update({f'a_{i}':f'<a_{i}>' for i in range(60)})
    p=AutoProcessor.from_pretrained(PROCESSOR,local_files_only=True,use_fast=True,extra_special_tokens=tokens)
    p.tokenizer.padding_side='right'
    actual=p.tokenizer.convert_tokens_to_ids(['<score>','<state>','<a_0>','<a_59>'])
    if actual!=[SCORE_ID,STATE_ID,ACTION_START_ID,ACTION_START_ID+59]:raise RuntimeError(('XR1 native special token identity',actual))
    return p

def resize(image,device):
    import math
    import torch
    image=image.to(device);h,w=image.shape[-2:];factor=32;max_pixels=160000
    # Native dimension rule is metadata. Pixel interpolation/normalization run CUDA.
    rh=max(factor,round(h/factor)*factor);rw=max(factor,round(w/factor)*factor)
    if rh*rw>max_pixels:
        scale=math.sqrt(h*w/max_pixels);rh=math.floor(h/scale/factor)*factor;rw=math.floor(w/scale/factor)*factor
    elif rh*rw<4*28*28:
        scale=math.sqrt(4*28*28/(h*w));rh=math.ceil(h*scale/factor)*factor;rw=math.ceil(w*scale/factor)*factor
    return torch.nn.functional.interpolate(image[None].float(),size=(rh,rw),mode='bicubic',align_corners=False,antialias=True)[0].round().clamp_(0,255).to(torch.uint8)

def messages(instruction,images):
    return [{'role':'user','content':[{'type':'text','text':'The following observations are captured from multiple views.\n# Ego View\n'},
        {'type':'image','image':images[0]},{'type':'text','text':'\n# Left-Wrist View\n'},
        {'type':'image','image':images[1]},{'type':'text','text':'\n# Right-Wrist View\n'},
        {'type':'image','image':images[2]},{'type':'text','text':f'\nGenerate robot actions for the task:\n{instruction} /no_cot'}]},
        {'role':'assistant','content':[{'type':'text','text':'<cot></cot>'}]}]

def encoded_state(item,stats,device):
    import torch
    joint=item['states']['joint'].to(device);state=torch.zeros((1,60),device=device)
    state[0,:6]=joint[:6];state[0,7]=joint[6];state[0,8:14]=joint[7:13];state[0,15]=joint[13]
    valid=stats['q99']>stats['q01'];out=torch.zeros_like(state)
    out[valid]=2*(state[valid]-stats['q01'][valid])/(stats['q99'][valid]+1e-6-stats['q01'][valid])-1
    return out.clamp(-1,1)[None]

def make_batch(item,p,stats,device):
    import torch
    images=[resize(item['decoded_images'][name],device) for name in ('cam_head','cam_left_wrist','cam_right_wrist')]
    prompt=item['metadata']['instruction'].strip().rstrip('.')+'.'
    value=p.apply_chat_template([messages(prompt,images)],tokenize=True,return_dict=True,return_tensors='pt',padding=True,
        images_kwargs={'do_resize':False,'device':device})
    batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in dict(value).items()}
    batch.update(state=encoded_state(item,stats,device),action=torch.zeros((1,30,60),device=device,dtype=torch.bfloat16))
    mask=torch.zeros((1,30,60),device=device,dtype=torch.bool);mask[:,:,EFFECTIVE]=True;batch['action_mask']=mask
    return batch

def training_batch(item,p,stats,device):
    """Original JsonDataset payload and CustomCollate, one exact microbatch."""
    import torch
    from torchvision.transforms.functional import adjust_brightness,adjust_contrast,adjust_hue,adjust_saturation
    ops=((adjust_brightness,1.+random.uniform(-32/255,32/255)),(adjust_contrast,random.uniform(.5,1.5)),
         (adjust_saturation,random.uniform(.5,1.5)),(adjust_hue,random.uniform(0.,0.)))
    flags=[random.randint(0,1)==0 for _ in ops]
    images=[]
    for name in ('cam_head','cam_left_wrist','cam_right_wrist'):
        value=resize(item['decoded_images'][name],device)
        for flag,(op,factor) in zip(flags,ops):
            if flag:value=op(value,factor)
        images.append(value)
    prompt=item['metadata']['instruction'].strip().rstrip('.')+'.'
    turns=messages(prompt,images)+[
        {'role':'user','content':[{'type':'text','text':'Robot state: <state>'}]},
        {'role':'assistant','content':[{'type':'text','text':''.join(f'<a_{i}>' for i in range(30))+'<score>'}]}]
    action=expert(item,stats,device);mask=torch.zeros_like(action,dtype=torch.bool);mask[:,EFFECTIVE]=True
    payload=dict(messages=turns,action=action,action_mask=mask,state=encoded_state(item,stats,device)[0],
        vlm_action_target=action,vlm_action_mask=mask,vlm_action_actual_length=30)
    if not hasattr(p,'_generation_native_collate'):
        import importlib.util
        spec=importlib.util.spec_from_file_location('_generation_XR1_original_collate',CODE/'mibot/data/collate/custom_collate.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        class GPUProcessor:
            def __getattr__(self,name):return getattr(p,name)
            def apply_chat_template(self,*args,**kwargs):
                kwargs.pop('do_resize',None)
                kwargs['images_kwargs']={'do_resize':False,'device':device}
                result=p.apply_chat_template(*args,**kwargs)
                return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in dict(result).items()}
        collate=module.CustomCollate.__new__(module.CustomCollate);collate.max_length=4096;collate.processor=GPUProcessor()
        p._generation_native_collate=collate
    with torch.device(device):return p._generation_native_collate([payload])

def reframe_quaternion(q):
    import torch
    from ..ee_geometry import multiply,normalize_quaternion
    P=q.new_tensor([.5,.5,-.5,.5]);return multiply(normalize_quaternion(q),P.expand_as(q))

def expert(item,stats,device):
    import torch
    from ..ee_geometry import multiply,rotate,rotation_vector
    A=item['states']['ee'].to(device).double();E=item['actions']['ee'][:30].to(device).double()
    raw=torch.zeros((30,60),device=device,dtype=torch.float32)
    for arm,slot in ((0,0),(8,8)):
        aq=reframe_quaternion(A[arm+3:arm+7]);eq=reframe_quaternion(E[:,arm+3:arm+7])
        inv=torch.cat((aq[:1],-aq[1:]));rel=multiply(inv.expand_as(eq),eq)
        raw[:,slot:slot+3]=rotate(inv.expand(len(E),4),E[:,arm:arm+3]-A[arm:arm+3]).float()
        raw[:,slot+3:slot+6]=rotation_vector(rel).float()
        raw[:,slot+6]=(E[:,arm+7]-A[arm+7]).float()
    return (raw-stats['mean'])/(stats['std']+1e-6)

def physical(native,item,stats):
    import torch
    from ..ee_geometry import multiply,rotate,canonical
    length=native.shape[-2]
    raw=native.float()*(stats['std'][None,:length]+1e-6)+stats['mean'][None,:length]
    A=item['states']['ee'].to(native.device).double();parts=[]
    for arm,slot in ((0,0),(8,8)):
        aq=reframe_quaternion(A[arm+3:arm+7]);delta=raw[...,slot:slot+3].double()
        pos=A[arm:arm+3]+rotate(aq.expand(delta.shape[:-1]+(4,)),delta)
        v=raw[...,slot+3:slot+6].double();theta=v.norm(dim=-1,keepdim=True)
        dq=torch.cat(((theta/2).cos(),v*(.5*torch.sinc(theta/(2*torch.pi)))),-1)
        qm=multiply(aq.expand_as(dq),dq);invP=qm.new_tensor([.5,-.5,.5,-.5]).expand_as(qm)
        quat=canonical(multiply(qm,invP));grip=A[arm+7]+raw[...,slot+6:slot+7].double()
        parts.append(torch.cat((pos,quat,grip),-1).float())
    return torch.cat(parts,-1)

class Capture:
    def __init__(self,model):self.model=model
    @contextmanager
    def capture(self):
        import torch
        self.nodes=[];self.Z=None;self.H=None
        def z(module,args,value):self.Z=value.detach().clone()
        def h(module,args):self.H=args[0].detach().clone()
        handles=[self.model.vlm.model.language_model.norm.register_forward_hook(z),self.model.action_output_layer.register_forward_pre_hook(h)]
        original=self.model.dit_forward;sig=inspect.signature(original)
        def forward(*args,**kwargs):
            argspec=sig.bind_partial(*args,**kwargs).arguments
            x=argspec['noisy_action'].detach().clone();t=argspec['timestep'].detach().clone()
            y=original(*args,**kwargs)
            self.nodes.append(dict(g=len(self.nodes),x=x,t=t,H=self.H,Y=y.detach().clone(),U=x+(1-t)*y.detach()))
            return y
        self.model.dit_forward=forward
        try:yield self
        finally:
            self.model.dit_forward=original
            for handle in handles:handle.remove()
