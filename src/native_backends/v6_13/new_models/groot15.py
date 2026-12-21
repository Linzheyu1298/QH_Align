from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""GR00T N1.5 base with the published Panda-Omron RoboCasa input recipe.

All source checkpoint tensors are restored. Main H is the GR-family
DiT proj_out_2 input, after final normalization and time modulation. The final
category-specific affine input is an additional mechanism tap.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

PROJECT=_repo
CACHE=Path(str(_assets/'paired'))
RECIPE=CACHE/'models/groot15_rc_recipe'
SOURCE_CONFIG=CACHE/'asset_metadata/gr15_rc_data_config.py'

def quaternion_matrix_native(q):
    # Exact official RoboCasa GR1.5 source function: scalar-first argument.
    # The frozen raw fields are passed as the published data recipe does.
    # No additional semantic quaternion permutation is introduced here.
    q=q.float();w,x,y,z=q.unbind(-1);two_s=2.0/(q*q).sum(-1)
    return torch.stack((1-two_s*(y*y+z*z),two_s*(x*y-z*w),two_s*(x*z+y*w),two_s*(x*y+z*w),1-two_s*(x*x+z*z),two_s*(y*z-x*w),two_s*(x*z-y*w),two_s*(y*z+x*w),1-two_s*(x*x+y*y)),-1).reshape(q.shape[:-1]+(3,3))

class Capture:
    def __init__(self,owner):
        self.owner=owner;self.nodes=[];self.noises=[];self.horizon=16
        self.layers=owner.policy.action_head.model.transformer_blocks
    def select(self,value):return value[:,-16:]
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.current_x=None;self.current_t=None;self.current_h=None;self.final_affine_input=None
        head=self.owner.policy.action_head
        def input_hook(module,args):
            self.current_x=args[0].detach().clone();self.current_t=args[1].detach().clone()
            if not self.noises:self.noises.append(self.current_x.detach().clone())
        def h_hook(module,args):self.current_h=self.select(args[0]).detach().clone()
        def affine_hook(module,args):self.final_affine_input=self.select(args[0]).detach().clone()
        def y_hook(module,args,y):
            self.nodes.append(dict(g=len(self.nodes),t=self.current_t,x=self.current_x,H=self.current_h,Y=self.select(y).detach().clone(),final_affine_input=self.final_affine_input))
        handles=[head.action_encoder.register_forward_pre_hook(input_hook),head.model.proj_out_2.register_forward_pre_hook(h_hook),head.action_decoder.layer2.register_forward_pre_hook(affine_hook),head.action_decoder.layer2.register_forward_hook(y_hook)]
        try:yield self
        finally:
            for h in handles:h.remove()
    def clean_estimate(self,node):
        s=node['t'].float().reshape(-1)[0]/1000
        return node['x'].float()+(1-s)*node['Y'].float()

class Native:
    def __init__(self,mid=27,bench='robocasa365'):
        if mid!=27 or bench!='robocasa365':raise ValueError('GR1.5 admitted Panda-Omron RC365 profile only')
        from ..core import bootstrap
        bootstrap();sys.path.insert(0,str(PROJECT/'scripts'))
        from native_backends.groot15_contract import construct,processor
        self.policy,cfg,self.init_path=construct(device='cuda')
        from safetensors.torch import load_file
        expected=set(self.policy.state_dict());loaded=set();files=[]
        for p in sorted(self.init_path.glob('model-*.safetensors')):
            state=load_file(str(p),device='cuda')
            if set(state)-expected or loaded.intersection(state):raise RuntimeError('N1.5 source keys differ')
            result=self.policy.load_state_dict(state,strict=False)
            if result.unexpected_keys:raise RuntimeError('N1.5 unexpected native source keys')
            loaded.update(state);files.append(dict(path=str(p),bytes=p.stat().st_size,mtime=p.stat().st_mtime));del state
        if loaded!=expected:raise RuntimeError(('N1.5 missing keys',sorted(expected-loaded)))
        self.policy.backbone.eagle_model.to(torch.bfloat16)
        self.policy.eval().requires_grad_(False);self.processor=processor()
        self.stats=json.loads((RECIPE/'experiment_cfg/metadata.json').read_text())['new_embodiment']['statistics']
        self.mid=mid;self.bench=bench;self.adapter=self;self.model=self.policy;self.checkpoint=str(self.init_path)
        self.init_scope='action_pretrained_base: every released N1.5 tensor including native action encoder/DiT/category decoder restored'
        self.initialization=dict(source_revision='4af2b622892f7dcb5aae5a3fb70bcb02dc217b96',source_checkpoint=str(self.init_path),loaded_tensors=len(loaded),all_native_keys_restored=True,files=files,recipe_source=str(SOURCE_CONFIG),recipe_revision='9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10',normalization_source=str(RECIPE/'experiment_cfg/metadata.json'))
        self.contract=dict(model_id=27,benchmark=bench,base_stage='action_pretrained_base',native_horizon=16,native_action_channels=32,effective_channels=list(range(12)),padding_channels=list(range(12,32)),H_width=1536,H_module='action_head.model.proj_out_2 input',H_position='native final DiT normalization and time modulation retained; state/future tokens excluded',H_suffix='proj_out_2 -> category decoder layer1 -> ReLU -> category decoder layer2 -> last16 action slots',extra_tap='final_affine_input: action_head.action_decoder.layer2 input, width1024',NFE=4,prediction_type='forward_time_flow_derivative',time_direction='noise0_to_clean1',alpha='s',sigma='1-s',native_clock='floor(1000*s)',U_formula='x+(1-t/1000)*Y',source_checkpoint=str(self.init_path),code_revision='4af2b622892f7dcb5aae5a3fb70bcb02dc217b96',normalization='published RC PandaOmron min/max; rotation6d absolute bounds[-1,1]; native binary action slots; no current-evaluation fit',state_dim_before_padding=20,state_dim=64,action_mode='RC365_published_EE7_then_mobile5',camera_order=['base_0_rgb','right_wrist_0_rgb','left_wrist_0_rgb'])
        self.hidden=Capture(self)
        
    def normalize(self,value,key):
        s=self.stats['state'][key]
        lo=torch.tensor(s['min'],device=value.device,dtype=value.dtype);hi=torch.tensor(s['max'],device=value.device,dtype=value.dtype)
        active=hi!=lo
        return torch.where(active,2*(value-lo)/torch.where(active,hi-lo,1.)-1,0.)
    def batch(self,item):
        from torchvision.transforms import functional as VF
        from torchvision.transforms import InterpolationMode
        raw=item['states']['mobile12'].to('cuda').float()
        ee_r=quaternion_matrix_native(raw[10:14])[...,:2,:].reshape(6)
        base_r=quaternion_matrix_native(raw[3:7])[...,:2,:].reshape(6)
        state=torch.cat((self.normalize(raw[7:10],'end_effector_position_relative'),ee_r,self.normalize(raw[14:16],'gripper_qpos'),self.normalize(raw[:3],'base_position'),base_r))
        images=[]
        for camera in ('base_0_rgb','right_wrist_0_rgb','left_wrist_0_rgb'):
            x=item['decoded_images'][camera].cuda();h,w=x.shape[-2:]
            x=VF.center_crop(x,[int(h*.95),int(w*.95)]);x=VF.resize(x,[224,224],interpolation=InterpolationMode.BILINEAR,antialias=True)
            images.append(x)
        content=[{'type':'image'} for _ in images]+[{'type':'text','text':item['metadata']['instruction']}]
        text=self.processor.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        values=self.processor(text=[text],images=images,return_tensors='pt',padding=True)
        batch={'eagle_'+k:v.cuda() for k,v in values.items()}
        batch['state']=F.pad(state,(0,44))[None,None]
        batch['state_mask']=F.pad(torch.ones_like(state,dtype=torch.bool),(0,44))[None,None]
        batch['embodiment_id']=torch.full((1,),31,device='cuda',dtype=torch.long)
        return batch
    def run(self,item,seed,capture=True):
        self.last_native_output=None
        torch.manual_seed(int(seed));torch.cuda.manual_seed(int(seed))
        batch=self.batch(item)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            if capture:
                with self.hidden.capture():out=self.policy.get_action(batch).action_pred
            else:out=self.policy.get_action(batch).action_pred
        self.last_native_output=out.detach().clone()
        self.contract['last_native_output_identity']='normalized_native_action'
        # Keep full normalized output before final robot projection.
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)
