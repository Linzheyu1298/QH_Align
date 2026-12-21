"""Pinned OpenDM DM0.5 with true native history, flow path and optimizer."""
from contextlib import contextmanager
import ast
import inspect
import json
import sys
import textwrap
import torch
import torch.nn.functional as F
from . import CACHE
from ..supplement.readout import pool

CODE=CACHE/'code/opendm-fe1ed79a22d81cc1bfbeb2b4418bbb79fc75fc50'
EFFECTIVE=list(range(14))

def imports():
    sys.path.insert(0,str(CACHE/'runtime/dm05_deps'));sys.path.insert(0,str(CODE))
    from opendm.model.dm05.dm05_arch import DM05Config,DM05ForConditionalGeneration
    return DM05Config,DM05ForConditionalGeneration

def load(mid=17,*,checkpoint_path=None,state_dict=None,stats_override=None,source_identity=None):
    Config,Model=imports();path=checkpoint_path if checkpoint_path is not None else CACHE/'models'/('dm05_mem' if mid==17 else 'dm05')
    cfg=Config.from_pretrained(path,local_files_only=True);cfg.num_flow_samples=1
    if cfg.chunk_size!=50:raise RuntimeError('DM05 released native50 horizon identity')
    cfg.vlm_config._attn_implementation={'':'sdpa','text_config':'sdpa','vision_config':'sdpa'}
    cfg.action_config._attn_implementation='sdpa'
    with torch.device('cuda'):
        if state_dict is None:
            model,info=Model.from_pretrained(path,config=cfg,dtype=torch.bfloat16,local_files_only=True,output_loading_info=True)
        else:
            model,info=Model.from_pretrained(None,config=cfg,state_dict=state_dict,dtype=torch.float32,
                device_map={'':'cuda:0'},local_files_only=True,output_loading_info=True)
    if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
        raise RuntimeError(('DM05 exact native restoration',info))
    precision='fp32_mixed' if mid==17 else 'bf16_mixed'
    model.freeze_vlm_embedding();model.set_precision_policy(precision)
    model.set_attention_implementation(llm_attn_implementation='sdpa',vision_attn_implementation='sdpa',action_attn_implementation='sdpa',bf16=True)
    model.enable_gradient_checkpointing(vlm_gradient_checkpointing=True,ae_gradient_checkpointing=True)
    if mid==17:model.float()
    from opendm.optimizer import MuonAdamW,mark_muon_parameters
    mark_muon_parameters(model)
    stats_path=CACHE/'models/native_bench_recipes/ckpt/RoboDojo/DM_05/RoboDojo-sim-arx_x5-ee-0/checkpoint-mm-robodojo/norm_stats.json' if mid==17 else CACHE/'models/dm05_rt_recipe/norm_stats.json'
    if stats_override is not None:stats_path=stats_override
    stats_data=json.loads(stats_path.read_text());stats=stats_data['norm_stats'] if 'norm_stats' in stats_data else stats_data
    identity=dict(model_id=mid,source_checkpoint=str(path),native_source=str(CODE),
        code_revision='fe1ed79a22d81cc1bfbeb2b4418bbb79fc75fc50',
        fixed_statistics_source=str(stats_path),source_loading=info,
        native_horizon=cfg.chunk_size,NFE=10,H_width=model.model.action_in_proj.out_features,
        native_history_slots=20 if mid==17 else 0,history_hz=1.,source_hz=25. if mid==17 else 30.,
        optimizer='original MuonAdamW',
        nominal_LR=2.5e-5 if mid==17 else 4e-5,betas=[.9,.95],eps=1e-8,weight_decay=1e-10,
        native_target_source='recorded joint commands' if mid==17 else 'native playground/dm05_robotwin2.py BuildAction(action_source=state): next50 actual joint states; E_cmd and E_state remain separate evaluation references',
        native_target_recipe=str(CODE/'playground/dm05_robotwin2.py') if mid==18 else None,
        precision='native fp32_mixed policy: FP32 parameters/moments, eligible BF16 autocast, explicit FP32 projections' if mid==17 else
            'native RoboTwin2 bf16_mixed default: BF16 model parameters, native MuonAdamW FP32 moments, explicit source FP32 action projections; BF16 training AMP and native inference context',
        attention_backend='native SDPA for text/vision/action; source configuration exposes this backend',
        freeze_scope='original tied VLM input embedding and LM head',
        init_scope='released robot pretrained base',CPU_optimizer_offload=False,
        input_transform='Torch CUDA port of native square padding/448 resize and published stochastic image transforms' if mid==17 else
            'native RoboTwin2 NoAugmentationPipeline: black square padding and448 bilinear resize, then native CUDA Gemma3 image processing; original formatted prompt sampling',
        robot_type='Aloha' if mid==17 else 'Aloha RoboTwin2',target_action_mode='absolute14')
    if source_identity is not None:
        identity.update(source_checkpoint=source_identity,init_scope='official fully adapted benchmark endpoint',
            source_loading_transport='bounded direct HTTP safetensor ranges into RAM-reserved native parameter tensors; no whole checkpoint file',
            source_parameter_dtype='original FP32 endpoint values, retained during strict native GPU restore',optimizer='none, evaluation only')
    return model,stats,identity

def processor(mid=17,*,checkpoint_path=None):
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(checkpoint_path if checkpoint_path is not None else CACHE/'models'/('dm05_mem' if mid==17 else 'dm05'),local_files_only=True,use_fast=True)

def norm(value,stats,kind):
    s=stats[kind];low=torch.tensor(s['q01'],device=value.device);high=torch.tensor(s['q99'],device=value.device)
    return torch.where((low==0)&(high==0),0.,(value-low)/(high-low+1e-6)*2-1)

def physical(value,stats):
    value=value[...,:14].float();s=stats['action'];low=torch.tensor(s['q01'],device=value.device);high=torch.tensor(s['q99'],device=value.device)
    return torch.where((low==0)&(high==0),0.,(value+1)/2*(high-low+1e-6)+low)

def expert(item,stats,horizon,mid=17):
    source=item['state_chunks']['joint'][1:1+horizon] if mid==18 else item['actions']['joint'][:horizon]
    if source.shape!=(horizon,14):raise RuntimeError('DM05 complete native14 target horizon')
    return F.pad(norm(source.cuda(),stats,'action'),(0,18))

def transform(image,training):
    from torchvision.transforms import functional as VF,InterpolationMode
    h,w=image.shape[-2:];s=max(h,w);v=F.pad(image.cuda(),((s-w)//2,s-w-(s-w)//2,(s-h)//2,s-h-(s-h)//2))
    v=F.interpolate(v[None].float(),(448,448),mode='bilinear',align_corners=False)[0].round().clamp(0,255).byte()
    if training:
        # Native RandomResizedCrop(scale=.95,ratio=1), Rotate[-2,2],
        # ColorJitter(.3,.4,.3,0), each independently p=.5.
        if bool(torch.rand((),device='cuda')<.5):
            side=round(448*(.95**.5));top=int(torch.randint(449-side,(),device='cuda'));left=int(torch.randint(449-side,(),device='cuda'))
            v=VF.resized_crop(v,top,left,side,side,[448,448],InterpolationMode.BILINEAR,antialias=False)
        if bool(torch.rand((),device='cuda')<.5):v=VF.rotate(v,float(torch.rand((),device='cuda')*4-2),InterpolationMode.BILINEAR,fill=0)
        if bool(torch.rand((),device='cuda')<.5):
            factors=torch.tensor([.3,.4,.3],device='cuda');factors=1+(torch.rand(3,device='cuda')*2-1)*factors
            operations=(VF.adjust_brightness,VF.adjust_contrast,VF.adjust_saturation)
            for index in torch.randperm(3,device='cuda').tolist():v=operations[index](v,float(factors[index]))
    return v

def history(item):
    if 'native_history_images' in item:
        return [value.cuda() for value in item['native_history_images']]
    raise KeyError("native_history_images")

def make_batch(item,processor,stats,mid=17,training=False):
    from opendm.constants.robot import HISTORY_TOKENS_PER_IMAGE,RobotType
    state=norm(item['states']['joint'].cuda(),stats,'state')
    bins=((state.clamp(-1,1)+1)/2*255).floor().long().clamp(0,255).tolist()
    task=item['metadata']['instruction']
    if mid==18:
        if training:
            import random
            # Source SampleRobotwin2TargetPrompt consumes both draws even
            # with a singleton original instruction and no subtask.
            random.random();task=random.choice([task])
        task=task.strip()
        if task and task[-1] not in '.!?。！？…':task+='.'
        text=f'Robot: {RobotType.ALOHA_ROBOTWIN2.value}\nOverall speed: 0.5\nTask: {task}\n'
    else:text=f"Robot: {RobotType.ALOHA.value}\nControl mode: joint\nOverall speed: 0.5\nTask: {task}.\n"
    old=history(item) if mid==17 else []
    if mid==17:text+='History images: '+'<unused1>'*(HISTORY_TOKENS_PER_IMAGE*(20-len(old)))+('<unused0>'*HISTORY_TOKENS_PER_IMAGE+'\n')*len(old)
    content=[dict(type='text',text=text)]
    for label,camera in zip(('Head','Left wrist','Right wrist'),('cam_head','cam_left_wrist','cam_right_wrist')):
        if content[-1]['type']=='text':content[-1]['text']+=label+' image: '
        else:content.append(dict(type='text',text=label+' image: '))
        content.append(dict(type='image',image=transform(item['decoded_images'][camera],training and mid==17)))
    content.append(dict(type='text',text='States: '+' '.join(map(str,bins))))
    # The native fast image processor directly accepts CUDA tensors. Metadata
    # tokenization stays on the CPU; pixel arithmetic is executed on CUDA.
    inputs=processor.apply_chat_template([dict(role='user',content=content)],tokenize=True,add_generation_prompt=True,
        return_dict=True,return_tensors='pt',device='cuda')
    inputs={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in inputs.items()}
    if inputs['input_ids'].shape[1]>1536:raise RuntimeError('native DM05 prompt exceeds declared1536; no silent truncation')
    if mid==17:
        history_mask=inputs['input_ids']==processor.tokenizer.convert_tokens_to_ids('<unused0>')
        inputs['token_type_ids']=inputs['token_type_ids'].clone();inputs['token_type_ids'][history_mask]=1
        inputs['history_mask']=history_mask
        if old:inputs['history_pixel_values']=processor.image_processor([transform(v,training) for v in old],return_tensors='pt',device='cuda')['pixel_values'].cuda()
    horizon=50
    inputs['action_mask']=torch.zeros((1,horizon,32),device='cuda');inputs['action_mask'][...,:14]=1
    if training:inputs['action']=expert(item,stats,horizon,mid)[None]
    return inputs

class Dispatch(torch.nn.Module):
    def __init__(self,native):super().__init__();self.native=native
    def forward(self,batch,return_loss=False):
        from contextlib import nullcontext
        context=torch.autocast('cuda',dtype=torch.bfloat16) if return_loss or self.native.precision_policy=='fp32_mixed' else nullcontext()
        with context:
            if return_loss and self.native.precision_policy=='bf16_mixed':
                # Zero-weight prefix anchor keeps inner FSDP output-gradient hooks active
                # under BF16 KV cache (matches dm05_arch.py).
                original=self.native._compute_prefix_cache;prefix=[]
                def observed(*args,**kwargs):
                    result=original(*args,**kwargs);prefix.append(result[1]);return result
                self.native._compute_prefix_cache=observed
                try:output=self.native(**batch)
                finally:self.native._compute_prefix_cache=original
                if len(prefix)!=1:raise RuntimeError('native training prefix cache identity')
                original_loss=output.loss
                output.loss=original_loss+prefix[0].sum(dtype=torch.float32)*0.0
                if not torch.equal(output.loss.detach(),original_loss.detach()):raise RuntimeError('FSDP zero-gradient output anchor changed native objective value')
                return output
            if return_loss:return self.native(**batch)
            return self.native.inference_action(**batch,diffusion_steps=10)

@contextmanager
def training_draws():
    """Return the native objective random draws."""
    observed=dict(noise=[],beta_sample=[],native_time=[])
    original_noise=torch.randn_like;original_beta=torch.distributions.Beta.sample
    def noise(value,*args,**kwargs):
        result=original_noise(value,*args,**kwargs)
        if result.ndim==3 and result.shape[-2:]==(50,32):observed['noise'].append(result.detach().clone())
        return result
    def beta(distribution,*args,**kwargs):
        result=original_beta(distribution,*args,**kwargs)
        if result.numel()<=8:
            value=result.detach().to('cuda',dtype=torch.float32)
            observed['beta_sample'].append(value.clone());observed['native_time'].append(value*.999+.001)
        return result
    torch.randn_like=noise;torch.distributions.Beta.sample=beta
    try:yield observed
    finally:torch.randn_like=original_noise;torch.distributions.Beta.sample=original_beta

class Capture:
    def __init__(self,model):self.model=model
    @contextmanager
    def capture(self):
        self.nodes=[];self.Z=None;self.current={};self.noises=[];self.prefix_calls=0
        randn=torch.randn
        def noise(*args,**kwargs):
            value=randn(*args,**kwargs)
            if value.ndim==3 and value.shape[-2:]==(self.model.config.chunk_size,32):self.noises.append(value.detach().clone())
            return value
        torch.randn=noise
        orig={n:getattr(self.model,n) for n in ('_compute_prefix_cache','_action_input_proj','_build_adarms_cond','_action_output_proj')}
        def prefix(**kwargs):
            result=orig['_compute_prefix_cache'](**kwargs);self.Z=result[1].detach().clone();self.prefix_calls+=1;return result
        def input_(x):
            self.current={'x':x.detach().clone()}
            return orig['_action_input_proj'](x)
        def time_(time,*args,**kwargs):self.current['t']=time.detach().clone();return orig['_build_adarms_cond'](time,*args,**kwargs)
        def output_(H):
            Y=orig['_action_output_proj'](H)
            self.nodes.append(dict(g=len(self.nodes),x=self.current['x'],t=self.current['t'],H=H.detach().clone(),Y=Y.detach().clone()))
            return Y
        self.model._compute_prefix_cache=prefix;self.model._action_input_proj=input_;self.model._build_adarms_cond=time_;self.model._action_output_proj=output_
        try:
            yield self
            if len(self.nodes)!=10 or self.prefix_calls!=1:raise RuntimeError(('DM05 complete original native sampler and single prefix',len(self.nodes),self.prefix_calls))
            for a,b in zip(self.nodes,self.nodes[1:]):
                error=(b['x'][...,:14]-(a['x']+a['Y']*(-.1))[...,:14]).abs().max()
                if float(error)!=0:raise RuntimeError(('DM05 original solver consumption',float(error)))
        finally:
            torch.randn=randn
            for name,method in orig.items():setattr(self.model,name,method)
    def pooled(self,batch,item,processor):
        from opendm.model.dm05.dm05_arch import HISTORY_PAD_TOKEN_ID
        ids=batch['input_ids'];native=batch['attention_mask'].bool()&(ids!=HISTORY_PAD_TOKEN_ID)
        image=batch['token_type_ids'].bool()&native
        task=item['metadata']['instruction'];values=ids[0].tolist()
        rendered=processor.tokenizer.decode(values,skip_special_tokens=False)
        encoded=processor.tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
        if encoded['input_ids']!=values:raise RuntimeError('DM05 rendered prompt token/offset identity')
        start=rendered.find('Task: '+task)
        if start<0:raise RuntimeError('DM05 native exact task text identity')
        start+=len('Task: ')
        taskmask=torch.tensor([[b>start and a<start+len(task) and b>a for a,b in encoded['offset_mapping']]],device=ids.device)
        strict=image|taskmask
        return {name:pool(self.Z,mask)[0] for name,mask in [('native_prefix',native),('image_task_span',strict&native)]}

def oracle(model,mid):
    source=textwrap.dedent(inspect.getsource(model.forward));tree=ast.parse(source)
    nodes=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and
        (t.id=='x_t' or (t.id=='u_t' and isinstance(n.value,ast.BinOp))) for t in n.targets)]
    algebra=compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),inspect.getsourcefile(model.forward),'exec');rows=[]
    for dtype in (torch.float32,torch.bfloat16):
        a=torch.randn((2,model.config.chunk_size,32),device='cuda',dtype=dtype);eps=torch.randn_like(a)
        t=torch.rand((2,1,1),device='cuda',dtype=dtype);scope=dict(action=a,noise=eps,time_expanded=t,action_mask=torch.ones_like(a))
        exec(algebra,{},scope);clean=scope['x_t'].float()-t.float()*scope['u_t'].float()
        error=(clean-a.float()).norm()/a.float().norm();tol=1e-5 if dtype==torch.float32 else .02
        if float(error)>tol:raise RuntimeError('native DM05 source oracle')
        rows.append(dict(model_id=mid,dtype=str(dtype),relative_L2=float(error),passed=True,tolerance_relative_L2=tol,native_source=source))
    return rows
