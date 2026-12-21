from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""LingBot custom-robot arm14/effector2 profile for G2 inputs."""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import torch
import torch.nn.functional as F
import yaml
from . import ROOT,TMP_ROOT,REVISION
from ..v6_13.new_models import lingbotv2 as author

PROFILE=TMP_ROOT/'coliseum_lingbot_profile'
BASE=TMP_ROOT/'assets/coliseum_lingbotv2'
SOURCE=TMP_ROOT/'coliseum_input_sources/lingbotv2'
CAMERAS=('cam_head','cam_left_wrist','cam_right_wrist')
CODE_REV='be969b8fd117fb70550c5d4bf4bc328211b5b1b6'
WEIGHT_REV='11c703bf6a5c1f45b3b69168482da11fdbba53d7'

def configuration():
 Config,native=author.imports()
 recipe=yaml.safe_load((SOURCE/'configs/vla/real_robot/real_robot.yaml').read_text())
 options=dict(recipe['model']);options.update(recipe['train'])
 options.update(tokenizer_path=str(author.QWEN),attention_implementation='eager',vit_attn_implementation='eager',use_compile=False,enable_fp32=False)
 cfg=Config(**options);cfg.use_cache=True
 from transformers import AutoConfig
 qcfg=AutoConfig.from_pretrained(author.QWEN,local_files_only=True)
 for k,v in qcfg.text_config.to_dict().items():
  if k in ('hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads','rms_norm_eps','rope_theta','vocab_size','max_position_embeddings','hidden_act','tie_word_embeddings'):setattr(cfg,k,v)
 cfg.vision_config=qcfg.vision_config
 return cfg,native,recipe

def robot_config():
 return dict(states=[{'observation.state.arm.position':{'origin_keys':[{'raw.state':{'start':0,'end':14}}]}},{'observation.state.effector.position':{'origin_keys':[{'raw.state':{'start':14,'end':16}}]}}],actions=[{'action.arm.position':{'origin_keys':[{'raw.action':{'start':0,'end':14}}],'subtract_state':True}},{'action.effector.position':{'origin_keys':[{'raw.action':{'start':14,'end':16}}],'subtract_state':False}}],images=['observation.images.camera_top','observation.images.camera_wrist_left','observation.images.camera_wrist_right'],norm_stats='set_explicitly_by_profile')

def prepare_components(board):
 cfg,native,recipe=configuration()
 from transformers import AutoProcessor
 processor=AutoProcessor.from_pretrained(author.QWEN,local_files_only=True,use_fast=True)
 origin='instruction' if board=='robust' else board
 norm=PROFILE/origin/'norm_stats.json'
 stats=json.loads(norm.read_text())
 if not stats['source_episode_disjoint'] or not stats['rebuilt_by_author_recipe']:raise ValueError('independent native normalization required')
 path=PROFILE/'g2_arm14_effector2.yaml';path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(yaml.safe_dump(robot_config(),sort_keys=False))
 return cfg,native,recipe,processor,stats,norm,path

def port_batch(item,cfg,processor,stats):
 from torchvision.transforms.functional import resize
 raw=item['states']['joint'].float().cuda()
 if raw.numel()!=16:raise ValueError('generic G2 arm14+gripper2 profile requires exactly16 real coordinates')
 groups=[]
 for name,x in [('arm.position',raw[:14]),('effector.position',raw[14:16])]:
  s=stats['norm_stats']['observation.state.'+name]
  # Publisher JSON -> NumPy float64 statistics, normalize then pad_and_concat
  # casts the canonical state to FP32 before policy BF16 conversion.
  lo=torch.tensor(s['mean'],device='cuda',dtype=torch.float64);scale=torch.tensor(s['std'],device='cuda',dtype=torch.float64)
  groups.append(((x.double()-lo)/(scale+1e-6)).float())
 state=torch.cat((groups[0],torch.zeros(14,device='cuda'),groups[1],torch.zeros(25,device='cuda')))
 image_values=[];grids=[]
 for cam in CAMERAS:
  image=resize(item['decoded_images'][cam].cuda().float(),[256,256],antialias=True)
  p=processor.image_processor(images=image,return_tensors='pt',device='cuda')
  image_values.append(p['pixel_values']);grids.append(p['image_grid_thw'][0])
 prompt=processor.tokenizer.apply_chat_template([{'role':'user','content':item['metadata']['instruction']}],tokenize=False,add_generation_prompt=False)
 text=processor.tokenizer([prompt],padding='max_length',padding_side='right',max_length=cfg.tokenizer_max_length,truncation=True,return_tensors='pt')
 return dict(images=torch.stack(image_values)[None].to(torch.bfloat16),img_masks=torch.ones((1,3),device='cuda',dtype=torch.bool),lang_tokens=text['input_ids'].cuda(),lang_masks=text['attention_mask'].cuda().bool(),state=state[None].to(torch.bfloat16),image_grid_thw=torch.stack(grids).cuda())

def original_batch(item,cfg,processor,recipe,norm,robot):
 """Run FeatureTransform on input observations."""
 import types,importlib.machinery
 name='lingbotvla.data.vla_data'
 if name not in sys.modules:
  module=types.ModuleType(name);module.__path__=[str(author.CODE/'lingbotvla/data/vla_data')]
  module.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True);sys.modules[name]=module
 from lingbotvla.data.vla_data.utils import FeatureTransform
 from torchvision.transforms.v2 import Resize
 data=SimpleNamespace(joints=[str(x) for x in recipe['data']['joints']],cameras=recipe['data']['cameras'],norm_type=[str(x) for x in recipe['data']['norm_type']])
 transform=FeatureTransform(str(robot),data,cfg,processor,chunk_size=cfg.chunk_size,norm_stats_path=str(norm),image_augment=False)
 observation={'raw.state':item['states']['joint'].float().cpu(),'task':item['metadata']['instruction']}
 for cam,key in zip(CAMERAS,['camera_top','camera_wrist_left','camera_wrist_right']):
  observation['observation.images.'+key]=Resize((256,256))(item['decoded_images'][cam].float().cuda())
 result=transform.apply(observation,policy_eval=True)
 values={key:result[key] for key in ['images','img_masks','lang_tokens','lang_masks','state','image_grid_thw']}
 return dict(images=values['images'][None].cuda().to(torch.bfloat16),img_masks=values['img_masks'][None].cuda(),lang_tokens=values['lang_tokens'][None].cuda(),lang_masks=values['lang_masks'][None].cuda(),state=values['state'][None].cuda().to(torch.bfloat16),image_grid_thw=values['image_grid_thw'].cuda())

def compare_inputs(items,board='robust'):
 cfg,_,recipe,processor,stats,norm,robot=prepare_components(board)
 result=[]
 for item in items:
  a=original_batch(item,cfg,processor,recipe,norm,robot);b=port_batch(item,cfg,processor,stats)
  metrics={k:dict(exact=torch.equal(a[k],b[k]),maximum_absolute_error=float((a[k].double()-b[k].double()).abs().amax()),shape=list(a[k].shape)) for k in a}
  result.append(dict(observation_id=item['metadata']['observation_id'],components=metrics))
  if not all(x['exact'] for x in metrics.values()):raise RuntimeError(('original Lingbot custom FeatureTransform input differs',result[-1]))
 return dict(passed=True,observations=result,original_entry='lingbotvla.data.vla_data.utils.FeatureTransform.apply(policy_eval=True) with complete original normalization/pad/images/language',production_backend='Torch CUDA image processor/state; exact source CPU normalization reference only for two real observations',source_revision=CODE_REV,profile_identity='generic custom robot (arm14+effector2)')

class Native:
 def __init__(self,mid=31,bench='robocoliseum',board='robust'):
  if mid!=31 or bench!='robocoliseum' or board!='robust':raise ValueError('G2 static-waist profile supports only the robust board')
  self.cfg,native,self.recipe,self.processor,self.stats,self.norm,self.robot=prepare_components(board)
  from transformers.modeling_utils import no_init_weights
  with torch.device('cuda'),author.native_eager_build(native),no_init_weights():self.policy=native.LingbotVlaV2Policy(self.cfg,eval=True)
  from safetensors.torch import load_file
  expected=set(self.policy.state_dict());loaded=set();files=[]
  for p in sorted(BASE.glob('model-*.safetensors')):
   state=load_file(str(p),device='cuda',backend='pread')
   if loaded.intersection(state) or set(state)-expected:raise RuntimeError('native Lingbot released key identity differs')
   self.policy.load_state_dict(state,strict=False);loaded.update(state);files.append(dict(path=str(p),bytes=p.stat().st_size,mtime=p.stat().st_mtime));del state
  if loaded!=expected:raise RuntimeError(('native Lingbot source missing',sorted(expected-loaded)[:30]))
  self.policy.to(dtype=torch.bfloat16).eval().requires_grad_(False)
  self.mid,self.bench,self.board=mid,bench,board;self.adapter=self;self.model=self.policy;self.checkpoint=str(BASE);self.init_path=BASE
  self.init_scope='action_pretrained_base: LingBot-v2 6B with custom arm14+effector2 profile and R0 mean/std'
  effective=list(range(14))+[28,29]
  self.contract=dict(model_id=mid,benchmark=bench,board=board,base_stage='action_pretrained_base',weight_repository='robbyant/lingbot-vla-v2-6b',source_revision=WEIGHT_REV,code_revision=CODE_REV,adapter_revision=REVISION,native_horizon=self.cfg.n_action_steps,native_action_channels=55,effective_channels=effective,padding_channels=[i for i in range(55) if i not in effective],state_effective_channels=effective,state_unrepresented_groups={'end.position':list(range(14,28)),'waist.position':list(range(30,34)),'head.position':list(range(34,36)),'base.position':list(range(36,39)),'hand.position':list(range(39,51)),'reserved':list(range(51,55))},static_waist_raw5=[-.83423,1.2172,.10025,0.,0.],waist_evidence=str(ROOT/'manifest/coliseum_waist_audit.json'),H_width=self.cfg.proj_width,H_module='model.action_out_proj input',H_position='last native adaptive-normalized MoE action suffix',NFE=self.cfg.num_steps,prediction_type='flow_derivative',U_formula='x-t*Y',time_direction='noise1_to_clean0',alpha='1-t',sigma='t',all_native_tensors_restored=True,partial_reinit=False,normalization='real_robot mean/std via 5000-bin moments',normalization_original_published=False,normalization_reconstructed=True,native_input_profile='custom-robot arm14+effector2 G2 field mapping',camera_order=list(CAMERAS),moe_backend='official fused_moe_forward groupGEMM fixed-order gather',precision='author deployment BF16 + eager attention',native_Q_contract='Gaussian 50x55; scoring selects effective 16 channels')
  self.initialization=dict(files=files,source_checkpoint=str(BASE),source_repository=self.contract['weight_repository'],weight_revision=WEIGHT_REV,strict_source_key_identity=True,loaded_tensors=len(loaded),target_weights_loaded=False,teacher_components_loaded=False,normalization_source=str(self.norm),native_training_recipe=str(SOURCE/'configs/vla/real_robot/real_robot.yaml'),robot_config=str(self.robot),processor=str(author.QWEN),source_code=str(author.CODE))
  self.hidden=author.Capture(self);self._prepared={}
  
 def batch(self,item):
  key=item['metadata']['observation_id']
  if key not in self._prepared:self._prepared={key:port_batch(item,self.cfg,self.processor,self.stats)}
  return self._prepared[key]
 def run(self,item,seed,capture=True):
  batch=self.batch(item);torch.manual_seed(int(seed));torch.cuda.manual_seed(int(seed))
  with torch.no_grad():
   if capture:
    with self.hidden.capture():out=self.policy.model.sample_actions(**batch)
   else:out=self.policy.model.sample_actions(**batch)
  self.last_native_output=out.detach().clone();self.contract['last_native_output_identity']='normalized_native_action'
  return None,{},list(self.hidden.nodes),list(self.hidden.noises)
