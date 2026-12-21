"""XR1 native pretrained architecture with the published RC mobile codec.

Uses the pretrained implementation because the exported RC config mismatches
its checkpoint projector depth and action position offsets.
"""
import ast
import inspect
import json
import random
import textwrap
from . import CACHE
from . import xr1 as original

CODE=original.CODE
WEIGHTS=original.WEIGHTS
RECIPE=CACHE/'models/xr1_rc_recipe'
EFFECTIVE=list(range(12))
ACTION_MODE='mobile12'
NOMINAL_LR=1e-5
NATIVE_HORIZON=16
processor=original.processor
Capture=original.Capture

def load():
    import torch
    model,_,identity=original.load();model.state_shape=(4,60);model.action_shape=(16,60)
    payload=json.loads((RECIPE/'preprocessor_config.json').read_text())['action_config']['robocasa365']
    stats={k:torch.tensor(payload[k],device='cuda',dtype=torch.float32) for k in ('mean','std')}
    if stats['mean'].shape!=(16,60) or not bool((stats['std'][:,:12]==1).all()) or bool(stats['std'][:,12:].any()) or bool(stats['mean'].any()):raise RuntimeError('XR1 exact published RC identity action codec')
    identity.update(fixed_statistics_source=str(RECIPE/'preprocessor_config.json'),benchmark='robocasa365',native_horizon=16,NFE=5,
        target_profile_revision='3a6d0293bfa90759d34a7fc48c2c62413cd7bcf4',state_history=4,observation_interval=2,observation_offsets=[-6,-4,-2,0],source_frequency_hz=20,
        source_state='published EE position3 / EE quaternion xyzw to axis-angle3 / gripper qpos2 / base position3 / base quaternion xyzw to axis-angle3, padded60; all4 true observations',
        source_action='all12 native mobile command components, published EE-first order, padded60;16 published slots',
        label_mapping='declared_XR1_family_code_version_proxy',exact_RC_export_architecture=False,
        proxy_evidence=dict(native_pretrained_projector_linears=2,HF_RC_export_code_projector_linears=3,
            HF_RC_published_checkpoint_projector_linears=2,
            published_checkpoint_index=str(RECIPE/'model.safetensors.index.json'),
            published_projector_weight_keys=['action_projector.layers.0.weight','action_projector.layers.2.weight'],
            export_code_checkpoint_depth_disagreement=True,
            native_action_position_offset=10,HF_RC_export_action_position_offset=0,
            original_projector_source=str(CODE/'mibot/models/VLA/xr1.py'),RC_export_source=str(RECIPE/'modeling_mibot.py')),
        initialization='all released native pretrained weights restored exactly; original auxiliary choice/score heads retained; target action horizon follows published16-slot RC profile',
        input_camera_order=['left','right','wrist'],native_inference='original native XR1 forward, complete configured16-slot /5-NFE generation',
        new_random_robot_layers=False)
    return model,stats,identity

def task_text(item):return item['metadata']['instruction']

def encoded_state(item,stats,device):
    import torch
    import torch.nn.functional as F
    from ..ee_geometry import rotation_vector
    state=item['observation_history']['states'].to(device).double()
    eeq=state[:,[13,10,11,12]];baseq=state[:,[6,3,4,5]]
    value=torch.cat((state[:,7:10],rotation_vector(eeq),state[:,14:16],state[:,:3],rotation_vector(baseq)),-1).float()
    if value.shape!=(4,14):raise RuntimeError('XR1 original RC four14-component state observations')
    return F.pad(value,(0,46))[None].bfloat16()

def images(item,training=False):
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import adjust_brightness,adjust_contrast,adjust_saturation,adjust_hue
    out=[]
    if training:
        ops=((adjust_brightness,1.+random.uniform(-32/255,32/255)),(adjust_contrast,random.uniform(.5,1.5)),
             (adjust_saturation,random.uniform(.5,1.5)),(adjust_hue,0.));flags=[random.randint(0,1)==0 for _ in ops]
    for name in ('base_0_rgb','right_wrist_0_rgb','left_wrist_0_rgb'):
        x=item['observation_history']['decoded_images'][name].cuda();h,w=x.shape[-2:];ch,cw=int(h*.95),int(w*.95);top,left=(h-ch)//2,(w-cw)//2
        x=F.interpolate(x[...,top:top+ch,left:left+cw].float(),(h,w),mode='bilinear',align_corners=False,antialias=True).round().clamp(0,255).byte()
        if training:
            for flag,(op,factor) in zip(flags,ops):
                if flag:x=op(x,factor)
        out.append(x)
    return out

def messages(item,videos):
    return [dict(role='user',content=[dict(type='text',text='Left camera: '),dict(type='video',video=videos[0]),
        dict(type='text',text='\nRight camera: '),dict(type='video',video=videos[1]),dict(type='text',text='\nWrist camera: '),dict(type='video',video=videos[2]),
        dict(type='text',text=f'\n\nGenerate robot actions for the task:\n{task_text(item)} /no_cot')]),
        dict(role='assistant',content=[dict(type='text',text='<cot></cot>')])]

def make_batch(item,p,stats,device):
    import torch
    value=p.apply_chat_template([messages(item,images(item))],tokenize=True,return_dict=True,return_tensors='pt',padding=True,
        images_kwargs=dict(do_resize=False,device=device),videos_kwargs=dict(do_resize=False,device=device))
    batch={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in dict(value).items()}
    mask=torch.zeros((1,16,60),device=device,dtype=torch.bool);mask[:,:,:12]=True
    batch.update(state=encoded_state(item,stats,device),action=torch.zeros((1,16,60),device=device,dtype=torch.bfloat16),action_mask=mask)
    return batch

def expert(item,stats,device):
    import torch.nn.functional as F
    from .rc365 import ACTION_PERM
    return F.pad(item['actions']['mobile12'][:16].to(device)[...,ACTION_PERM],(0,48))

def physical(value,item,stats):
    import torch
    from .rc365 import ACTION_PERM
    return value[...,:12].float().index_select(-1,torch.argsort(torch.tensor(ACTION_PERM,device=value.device)))

def training_batch(item,p,stats,device):
    import importlib.util
    import torch
    turns=messages(item,images(item,True))+[
        dict(role='user',content=[dict(type='text',text='Robot state: '+'<state>'*4)]),
        dict(role='assistant',content=[dict(type='text',text=''.join(f'<a_{i}>' for i in range(16))+'<score>')])]
    action=expert(item,stats,device);mask=torch.zeros_like(action,dtype=torch.bool);mask[:,:12]=True
    payload=dict(messages=turns,action=action,action_mask=mask,state=encoded_state(item,stats,device)[0],
        vlm_action_target=action,vlm_action_mask=mask,vlm_action_actual_length=16)
    if not hasattr(p,'_generation_native_collate'):
        spec=importlib.util.spec_from_file_location('_v5_XR1_RC_native_collate',CODE/'mibot/data/collate/custom_collate.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        class GPUProcessor:
            def __getattr__(self,name):return getattr(p,name)
            def apply_chat_template(self,*args,**kwargs):
                kwargs.pop('do_resize',None);kwargs['images_kwargs']=dict(do_resize=False,device=device);kwargs['videos_kwargs']=dict(do_resize=False,device=device)
                result=p.apply_chat_template(*args,**kwargs)
                return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in dict(result).items()}
        collate=module.CustomCollate.__new__(module.CustomCollate);collate.max_length=4096;collate.processor=GPUProcessor();p._generation_native_collate=collate
    with torch.device(device):return p._generation_native_collate([payload])

def oracle_rows(model):
    import torch
    source=textwrap.dedent(inspect.getsource(model.forward));tree=ast.parse(source)
    assignments=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('noisy_action','target') for t in n.targets)]
    assignments=[n for n in assignments if any(isinstance(t,ast.Name) and t.id=='noisy_action' for t in n.targets) or isinstance(n.value,ast.BinOp)]
    if len(assignments)!=2:raise RuntimeError('XR1 actual native interpolation/derivative source identity')
    code=compile(ast.fix_missing_locations(ast.Module(body=assignments,type_ignores=[])),inspect.getsourcefile(model.forward),'exec');rows=[]
    for dtype in (torch.float32,torch.bfloat16):
        a=torch.randn((2,16,60),device='cuda',dtype=dtype);eps=torch.randn_like(a);t=torch.rand((2,1,1),device='cuda',dtype=dtype)
        scope=dict(action=a,noise=eps,timestep=t);exec(code,{},scope);U=scope['noisy_action'].float()+(1-t.float())*scope['target'].float()
        error=(U-a.float()).norm()/a.float().norm();tol=1e-5 if dtype==torch.float32 else .02
        if float(error)>tol:raise RuntimeError('XR1 RC native oracle conversion')
        rows.append(dict(model_id=16,benchmark='robocasa365',dtype=str(dtype),native_shape=[2,16,60],relative_L2=float(error),tolerance_relative_L2=tol,passed=True,
            actual_native_training_function=inspect.getsourcefile(model.forward),source=ast.unparse(ast.Module(body=assignments,type_ignores=[]))))
    return rows
