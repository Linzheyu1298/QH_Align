"""Original XR-0 training network, released HF leaves, pinned Dojo codec."""
from contextlib import contextmanager
import ast
import importlib
import inspect
import json
import math
import random
import sys
import types
from . import CACHE

CODE=CACHE/'code/XPolicyLab/policy/Xiaomi_Robotics_0/xiaomi_robotics_0/xr0'
WEIGHTS=CACHE/'models/xr0'
EFFECTIVE=list(range(13))+list(range(14,27))
ACTION_MODE='joint'
NOMINAL_LR=1e-4
STATS=CACHE/'models/native_bench_recipes/ckpt/RoboDojo/Xiaomi_Robotics_0/RoboDojo-sim-arx_x5-ee-0/config.py'

def native_imports():
    sys.path.insert(0,str(CACHE/'runtime/xr1_deps'))
    from mmengine import Registry
    for name,rel in [('mibot',''),('mibot.models','models'),('mibot.models.VLA','models/VLA'),('mibot.models.VLM','models/VLM'),('mibot.utils','utils')]:
        if name not in sys.modules:
            m=types.ModuleType(name);m.__path__=[str(CODE/'mibot'/rel)];sys.modules[name]=m
    if not hasattr(sys.modules['mibot.models'],'MIMODEL'):sys.modules['mibot.models'].MIMODEL=Registry('MIMODEL')
    return importlib.import_module('mibot.models.VLA.XR0')

def load(device='cuda:0'):
    import torch
    from safetensors import safe_open
    module=native_imports();config=json.loads((WEIGHTS/'config.json').read_text())
    config_cls=module.Qwen3VLForConditionalGeneration.config_class
    c=config_cls(**config['vlm_config']);factory=module.Qwen3VLForConditionalGeneration.from_pretrained
    build=module.Qwen3VLForConditionalGeneration._from_config
    rotary_factory=module.Qwen3VLTextConfig.from_pretrained
    module.Qwen3VLForConditionalGeneration.from_pretrained=lambda *a,**kw:build(c,torch_dtype=torch.bfloat16,attn_implementation='sdpa')
    module.Qwen3VLTextConfig.from_pretrained=lambda *a,**kw:module.Qwen3VLTextConfig(**config['vlm_config']['text_config'])
    try:
        with torch.device(device):model=module.XR0(training_repeat=4,enable_freq=True,async_train=False)
    finally:
        module.Qwen3VLForConditionalGeneration.from_pretrained=factory;module.Qwen3VLTextConfig.from_pretrained=rotary_factory
    expected=model.state_dict();seen=set();index=json.loads((WEIGHTS/'model.safetensors.index.json').read_text())['weight_map']
    with torch.no_grad():
        for filename in sorted(set(index.values())):
            with safe_open(WEIGHTS/filename,framework='pt',device='cpu') as f:
                for key in f.keys():
                    if key not in expected:raise RuntimeError(('XR0 native unexpected leaf',key))
                    value=f.get_tensor(key).to(device)
                    if value.shape!=expected[key].shape:raise RuntimeError(('XR0 native shape',key,value.shape,expected[key].shape))
                    expected[key].copy_(value);seen.add(key);del value
    missing=set(expected)-seen
    if missing:
        if missing!={'vlm.lm_head.weight'} or model.vlm.lm_head.weight is not model.vlm.model.language_model.embed_tokens.weight:
            raise RuntimeError(('XR0 native missing leaves without exact tied alias',sorted(missing)))
    # Zero-valued final-prefix anchor keeps sharded VLM block backward hooks live for internal KV reads.
    prefix={}
    def remember(module,args,result):
        if model.training and torch.is_grad_enabled():prefix['value']=result
    model.vlm.model.language_model.norm.register_forward_hook(remember)
    native_forward=model.forward
    def distributed_forward(batch,return_loss=False):
        result=native_forward(batch,return_loss=return_loss)
        if return_loss:
            result=dict(result);result['loss']=result['loss']+prefix.pop('value').sum(dtype=torch.float32)*0.
        return result
    model.forward=distributed_forward
    tree=ast.parse(STATS.read_text());expression=next(n.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='data' for t in n.targets))
    class DictLiterals(ast.NodeTransformer):
        def visit_Call(self,node):
            if not isinstance(node.func,ast.Name) or node.func.id!='dict' or node.args or any(k.arg is None for k in node.keywords):
                raise ValueError('native metadata admits only literal dict constructors')
            return ast.Dict(keys=[ast.Constant(k.arg) for k in node.keywords],values=[self.visit(k.value) for k in node.keywords])
    data=ast.literal_eval(DictLiterals().visit(expression))
    values=data['params']['train_datasets'];stats={k:torch.tensor(values[k],device=device,dtype=torch.float32) for k in ('mean','std')}
    return model.eval(),stats,dict(source=str(CODE),source_revision='128e626278ef753fa8a86b16e3425a6359388b4c',
        weight_path=str(WEIGHTS),weight_revision='50276c277f7d5c9b1a52fcecdea79045568c6916',loaded_tensors=len(seen),exact_tied_aliases=sorted(missing),
        parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        native_horizon=30,NFE=5,native_channels=32,effective_channels=EFFECTIVE,fixed_statistics_source=str(STATS),statistics_fit_on_current_holdout=False,
        frozen_scope='original input embedding only',actual_attention_backend='native custom Qwen3VL SDPA',
        native_optimizer_recipe='native FusedAdam beta.9/.95 eps1e-8 wd.1 bias/norm exclusions; nominal maximum1e-4',
        native_target='EE slots use recorded next state as original converter; joint/gripper slots use recorded command; mixed target retained explicitly',
        distributed_graph_adaptation='zero-valued last-prefix anchor keeps sharded VLM KV autograd paths live',
        principal_physical_decode='issued absolute joint14; EE decoded outputs retained as a separately typed secondary target')

def processor():
    native_imports()
    from transformers import AutoProcessor
    # Training uses the original Qwen processor, before HF deployment adds its
    # robot-specific state/action transport. Same tokenizer and vision identity.
    return AutoProcessor.from_pretrained(CACHE/'models/qwen4_processor',local_files_only=True,use_fast=True)

def resize(image,device):
    import torch
    h,w=image.shape[-2:];factor=32;rh=max(factor,round(h/factor)*factor);rw=max(factor,round(w/factor)*factor)
    if rh*rw>90000:
        scale=math.sqrt(h*w/90000);rh=max(factor,math.floor(h/scale/factor)*factor);rw=max(factor,math.floor(w/scale/factor)*factor)
    return torch.nn.functional.interpolate(image[None].to(device).float(),(rh,rw),mode='bicubic',align_corners=False,antialias=True)[0].round().clamp(0,255).byte()

def make_batch(item,p,stats,device,training=False):
    import torch
    from .xr1 import messages
    from torchvision.transforms import functional as VF
    images=[]
    operations=((VF.adjust_brightness,1+random.uniform(-32/255,32/255)),(VF.adjust_contrast,random.uniform(.5,1.5)),
        (VF.adjust_saturation,random.uniform(.5,1.5)),(VF.adjust_hue,0.)) if training else ()
    flags=[random.randint(0,1)==0 for _ in operations]
    for name in ('cam_head','cam_left_wrist','cam_right_wrist'):
        image=resize(item['decoded_images'][name],device)
        if training:
            h,w=image.shape[-2:];ch,cw=int(h*.95),int(w*.95);top=int(torch.randint(h-ch+1,(),device=device));left=int(torch.randint(w-cw+1,(),device=device))
            image=VF.resized_crop(image,top,left,ch,cw,[h,w])
            for use,(op,value) in zip(flags,operations):
                if use:image=op(image,value)
        images.append(image)
    prompt=item['metadata']['instruction'].strip().rstrip('.')+'.'
    inputs=p.apply_chat_template([messages(prompt,images)],tokenize=True,return_dict=True,return_tensors='pt',padding=True,images_kwargs={'do_resize':False,'device':device})
    batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in dict(inputs).items()}
    state=torch.zeros((1,1,32),device=device);joint=item['states']['joint'].to(device)
    state[0,0,6]=joint[6];state[0,0,7:13]=joint[:6];state[0,0,20]=joint[13];state[0,0,21:27]=joint[7:13]
    mask=torch.zeros((1,30,32),device=device,dtype=torch.bool);mask[...,EFFECTIVE]=True
    batch.update(state=state,action_mask=mask,action=expert(item,stats,device)[None] if training else torch.zeros((1,30,32),device=device))
    return batch

def training_batch(item,p,stats,device):return make_batch(item,p,stats,device,True)

def expert(item,stats,device):
    import torch
    from ..ee_geometry import multiply,rotate,rotation_vector
    A=item['states']['ee'].to(device).double();E=item['state_chunks']['ee'][1:31].to(device).double()
    J=item['states']['joint'].to(device);C=item['actions']['joint'][:30].to(device)
    out=torch.zeros((30,32),device=device)
    for arm,base,ja in ((0,0,0),(8,14,7)):
        q=A[arm+3:arm+7];inv=torch.cat((q[:1],-q[1:]));eq=E[:,arm+3:arm+7]
        out[:,base:base+3]=rotate(inv.expand(30,4),E[:,arm:arm+3]-A[arm:arm+3]).float()
        out[:,base+3:base+6]=rotation_vector(multiply(inv.expand_as(eq),eq)).float()
        out[:,base+6]=C[:,ja+6]-J[ja+6];out[:,base+7:base+13]=C[:,ja:ja+6]-J[ja:ja+6]
    return (out-stats['mean'])/(stats['std']+1e-6)

def physical(native,item,stats):
    import torch
    length=native.shape[-2];raw=native.float()*(stats['std'][None,:length]+1e-6)+stats['mean'][None,:length];J=item['states']['joint'].to(native.device)
    return torch.cat((raw[...,7:13]+J[:6],raw[...,6:7]+J[6],raw[...,21:27]+J[7:13],raw[...,20:21]+J[13]),-1)

class Capture:
    def __init__(self,model):self.model=model
    @contextmanager
    def capture(self):
        self.nodes=[];self.Z=None;self.H=None
        def z(module,args,result):self.Z=result.detach().clone()
        def h(module,args):self.H=args[0].detach().clone()
        handles=[self.model.vlm.model.language_model.norm.register_forward_hook(z),self.model.action_output_layer.register_forward_pre_hook(h)]
        original=self.model.dit_forward;signature=inspect.signature(original)
        def observe(*args,**kwargs):
            bound=signature.bind_partial(*args,**kwargs).arguments;x=bound['noisy_action'].detach().clone();t=bound['t'].detach().clone();result=original(*args,**kwargs)
            self.nodes.append(dict(g=len(self.nodes),x=x,t=t,H=self.H,Y=result.detach().clone()));return result
        self.model.dit_forward=observe
        try:yield self
        finally:
            self.model.dit_forward=original
            for handle in handles:handle.remove()
