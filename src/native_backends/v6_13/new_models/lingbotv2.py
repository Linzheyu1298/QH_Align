from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""Official LingBot-VLA-v2 action base and its native RoboTwin interface."""
from contextlib import contextmanager
import importlib.machinery
import json
from pathlib import Path
import sys
import types
import yaml
import torch
import torch.nn.functional as F

CACHE=Path(str(_assets/'paired'))
CODE=CACHE/'code/lingbotv2'
BASE=CACHE/'models/lingbotv2'
QWEN=Path(str(_assets/'generation/models/qwen4_processor'))

def imports():
    sys.path[:0]=[str(CACHE/'runtime/lingbot_deps'),str(CODE)]
    # Load inference modules directly to skip training dataloaders/distributed imports.
    for name,rel in [('lingbotvla.models','lingbotvla/models'),('lingbotvla.ops','lingbotvla/ops'),('lingbotvla.data','lingbotvla/data')]:
        if name not in sys.modules:
            p=types.ModuleType(name);p.__path__=[str(CODE/rel)];p.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True);sys.modules[name]=p
    from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config
    from lingbotvla.models.vla.lingbot_vla import modeling_lingbot_vla_v2 as native
    from lingbotvla.models.vla.lingbot_vla.qwen2_action_expert import apply_lingbot_qwen2_patch
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert
    from lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla import apply_lingbot_qwen3_vl_patch
    apply_lingbot_qwen2_patch();apply_lingbot_qwen3_vl_patch()
    # Use fixed-order gather instead of robby_moe atomic_add for deterministic output.
    qwen2_action_expert.robby_moe_forward=None
    return LingbotVLAV2Config,native

@contextmanager
def native_eager_build(native):
    originals=[]
    # Override the constructor FlashAttention2 setting to eager attention.
    for cls in (native.Qwen3VLForConditionalGeneration,native.Qwen2ForCausalLM):
        original=cls._from_config.__func__;originals.append((cls,cls.__dict__.get('_from_config')))
        def build(actual_cls,cfg,*a,_original=original,**kw):
            cfg._attn_implementation='eager'
            for key in ('text_config','vision_config'):
                sub=getattr(cfg,key,None)
                if sub is not None:sub._attn_implementation='eager'
            return _original(actual_cls,cfg,*a,**kw)
        cls._from_config=classmethod(build)
    try:yield
    finally:
        for cls,original in originals:
            if original is None:delattr(cls,'_from_config')
            else:setattr(cls,'_from_config',original)

def build(device='cuda'):
    Config,native=imports()
    recipe=yaml.safe_load((CODE/'configs/vla/robotwin/robotwin.yaml').read_text())
    options=dict(recipe['model']);options.update(recipe['train']);options.update(tokenizer_path=str(QWEN),attention_implementation='eager',vit_attn_implementation='eager',use_compile=False,enable_fp32=False)
    cfg=Config(**options);cfg.use_cache=True
    from transformers import AutoConfig
    qcfg=AutoConfig.from_pretrained(QWEN,local_files_only=True)
    for k,v in qcfg.text_config.to_dict().items():
        if k in ('hidden_size','intermediate_size','num_hidden_layers','num_attention_heads','num_key_value_heads','rms_norm_eps','rope_theta','vocab_size','max_position_embeddings','hidden_act','tie_word_embeddings'):setattr(cfg,k,v)
    cfg.vision_config=qcfg.vision_config
    from transformers.modeling_utils import no_init_weights
    with torch.device(device),native_eager_build(native),no_init_weights():model=native.LingbotVlaV2Policy(cfg,eval=True)
    return model,cfg,recipe

class Capture:
    def __init__(self,owner):
        self.owner=owner;self.nodes=[];self.noises=[];self.horizon=owner.policy.config.n_action_steps
        self.layers=owner.policy.model.qwenvl_with_expert.qwen_expert.model.layers
    def select(self,value):return value[:,-self.horizon:]
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.live_h=None
        core=self.owner.policy.model;method=core.predict_velocity
        def h(module,args):self.live_h=args[0].detach().clone()
        handle=core.action_out_proj.register_forward_pre_hook(h)
        def call(state,prefix_pad_masks,past_key_values,x_t,timestep,**kw):
            x=x_t.detach().clone();t=timestep.detach().clone()
            if not self.noises:self.noises.append(x.detach().clone())
            y=method(state,prefix_pad_masks,past_key_values,x_t,timestep,**kw)
            self.nodes.append(dict(g=len(self.nodes),t=t,x=x,H=self.live_h,Y=y.detach().clone()))
            return y
        core.predict_velocity=call
        try:yield self
        finally:core.predict_velocity=method;handle.remove()
    def clean_estimate(self,node):return node['x'].float()-node['t'].float().reshape(-1)[0]*node['Y'].float()

class Native:
    def __init__(self,mid=31,bench='robotwin'):
        if mid!=31 or bench!='robotwin':raise ValueError('LingBot-v2 currently has the official RoboTwin robot profile')
        from ..core import bootstrap
        bootstrap();self.policy,self.cfg,self.recipe=build('cuda')
        from safetensors.torch import load_file
        expected=set(self.policy.state_dict());loaded=set();files=[]
        for p in sorted(BASE.glob('model-*.safetensors')):
            state=load_file(str(p),device='cuda',backend='pread')
            if loaded.intersection(state) or set(state)-expected:raise RuntimeError(('LingBot base key identity',sorted(set(state)-expected)[:10]))
            result=self.policy.load_state_dict(state,strict=False)
            if result.unexpected_keys:raise RuntimeError('LingBot unexpected tensor names')
            loaded.update(state);files.append(dict(path=str(p),bytes=p.stat().st_size,mtime=p.stat().st_mtime));del state
        if loaded!=expected:raise RuntimeError(('LingBot missing source tensors',sorted(expected-loaded)[:30]))
        self.policy.to(dtype=torch.bfloat16).eval().requires_grad_(False)
        from transformers import AutoProcessor
        self.processor=AutoProcessor.from_pretrained(QWEN,local_files_only=True,use_fast=True)
        self.stats=json.loads((CODE/'assets/norm_stats/robotwin.json').read_text())['norm_stats']
        self.mid=mid;self.bench=bench;self.adapter=self;self.model=self.policy;self.init_path=BASE;self.checkpoint=str(BASE)
        self.init_scope='action_pretrained_base: LingBot-v2 6B (MoE action expert and depth/video query heads)'
        effective=list(range(12))+[28,29]
        self.contract=dict(model_id=31,benchmark=bench,base_stage='action_pretrained_base',source_checkpoint=str(BASE),source_revision='11c703bf6a5c1f45b3b69168482da11fdbba53d7',code_revision='be969b8fd117fb70550c5d4bf4bc328211b5b1b6',native_horizon=self.cfg.n_action_steps,native_action_channels=55,effective_channels=effective,padding_channels=[i for i in range(55) if i not in effective],H_width=self.cfg.proj_width,H_module='model.action_out_proj input',H_position='last native Qwen2 MoE expert adaptive normalization; action suffix only',NFE=self.cfg.num_steps,prediction_type='flow_derivative',time_direction='noise1_to_clean0',alpha='1-t',sigma='t',U_formula='x-t*Y',precision='native BF16 policy inference; eager attention as official deployment',normalization='published RoboTwin q01/q99 bounds without clip +1e-6; arm slots0:12, zero12:28, effector28:30, pad30:55',camera_order=['cam_head','cam_left_wrist','cam_right_wrist'],all_native_tensors_restored=True,teacher_components_loaded=False)
        self.initialization=dict(source_checkpoint=str(BASE),files=files,loaded_tensors=len(loaded),strict_source_key_identity=True,normalization_source=str(CODE/'assets/norm_stats/robotwin.json'),native_training_recipe=str(CODE/'configs/vla/robotwin/robotwin.yaml'),processor=str(QWEN),extra_weights_downloaded=False)
        self.hidden=Capture(self);self._prepared={}
        self.contract['moe_backend']='official fused_moe_forward group-GEMM and fixed-order moe_gather; original tensor layout; robby floating atomic-add backend disabled after complete-output replay failure'
        
    def normalized(self,value,key):
        s=self.stats[key];lo=torch.tensor(s['q01'],device=value.device,dtype=value.dtype);hi=torch.tensor(s['q99'],device=value.device,dtype=value.dtype)
        return (value-lo)/(hi-lo+1e-6)*2.0-1.0
    def batch(self,item):
        key=item['metadata'].get('observation_id',item['metadata'].get('source_query_id'))
        if key in self._prepared:return self._prepared[key]
        from torchvision.transforms.functional import resize
        raw=item['states']['joint'].float().cuda();arms=raw[torch.tensor(list(range(6))+list(range(7,13)),device=raw.device)];grip=raw[[6,13]]
        state=torch.cat((F.pad(self.normalized(arms,'observation.state.arm.position'),(0,2)),torch.zeros(14,device='cuda'),self.normalized(grip,'observation.state.effector.position'),torch.zeros(25,device='cuda')))
        image_values=[];grids=[]
        for cam in ('cam_head','cam_left_wrist','cam_right_wrist'):
            image=resize(item['decoded_images'][cam].cuda().float(),[256,256],antialias=True)
            p=self.processor.image_processor(images=image,return_tensors='pt',device='cuda')
            image_values.append(p['pixel_values']);grids.append(p['image_grid_thw'][0])
        prompt=self.processor.tokenizer.apply_chat_template([{'role':'user','content':item['metadata']['instruction']}],tokenize=False,add_generation_prompt=False)
        text=self.processor.tokenizer([prompt],padding='max_length',padding_side='right',max_length=self.cfg.tokenizer_max_length,truncation=True,return_tensors='pt')
        value=dict(images=torch.stack(image_values)[None].to(torch.bfloat16),img_masks=torch.ones((1,3),device='cuda',dtype=torch.bool),lang_tokens=text['input_ids'].cuda(),lang_masks=text['attention_mask'].cuda().bool(),state=state[None].to(torch.bfloat16),image_grid_thw=torch.stack(grids).cuda())
        self._prepared={key:value};return value
    def run(self,item,seed,capture=True):
        self.last_native_output=None
        batch=self.batch(item);torch.manual_seed(int(seed));torch.cuda.manual_seed(int(seed))
        with torch.no_grad():
            if capture:
                with self.hidden.capture():out=self.policy.model.sample_actions(**batch)
            else:out=self.policy.model.sample_actions(**batch)
        self.last_native_output=out.detach().clone()
        self.contract['last_native_output_identity']='normalized_native_action'
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)
