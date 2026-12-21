from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""LingBot-VLA V1 4B: original Dojo deployment and original75-channel graph."""
import ast,gc,importlib.machinery,json,sys,time,types
from contextlib import contextmanager
from pathlib import Path
import torch
from . import ROOT,TMP_ROOT

SOURCE=TMP_ROOT/'dojo/source/XPolicyLab/policy/LingBot_VLA'
CODE=SOURCE/'lingbot_vla'
BASE=TMP_ROOT/'assets/lingbot_v1_4b'
PROCESSOR=BASE/'qwen25'
SOURCE_REV='6baccd57ff958570d0db1588370289ee36c8bb70'
WEIGHT_REV='87712223fb463f0f6a6565f8feba64c35418e393'

def imports():
    sys.path[:0]=[str(TMP_ROOT/'envs/lingbot_v1'),str(TMP_ROOT/'dojo/source/lerobot_lingbot_v1'),str(CODE)]
    # Inference only mentions ipdb in commented breakpoints; fail if invoked.
    import importlib.util
    if importlib.util.find_spec('ipdb') is None:
        debug=types.ModuleType('ipdb');debug.__spec__=importlib.machinery.ModuleSpec('ipdb',loader=None)
        def unavailable(*args,**kwargs):raise RuntimeError('interactive debug breakpoint is outside native inference')
        debug.set_trace=unavailable;sys.modules['ipdb']=debug
    # Load inference modules directly without training registries.
    for name,relative in [('lingbotvla.models','lingbotvla/models'),('lingbotvla.data','lingbotvla/data'),('lingbotvla.data.vla_data','lingbotvla/data/vla_data')]:
        if name not in sys.modules:
            package=types.ModuleType(name);package.__path__=[str(CODE/relative)];package.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True);sys.modules[name]=package
    from lingbotvla.models.vla.pi0 import modeling_lingbot_vla as native
    from lingbotvla.models.vla.pi0 import qwenvl_in_vla
    # Bind the rotary helper used by the eager visual path from the adjacent transformer module.
    if not hasattr(qwenvl_in_vla,'rotate_half'):qwenvl_in_vla.rotate_half=native.rotate_half
    from lingbotvla.data.vla_data import transform
    from lerobot.common.policies.pi0.configuration_pi0 import PI0Config
    from transformers import AutoConfig,AutoProcessor
    return native,transform,PI0Config,AutoConfig,AutoProcessor

def original_outer(native,transform):
    import numpy as np
    from PIL import Image
    from torch import Tensor
    from typing import Union
    path=SOURCE/'model.py';tree=ast.parse(path.read_text());nodes=[]
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name=='merge_qwen_config':nodes.append(node)
        if isinstance(node,ast.ClassDef) and node.name in ('PolicyPreprocessMixin','LingBotVlaInferencePolicy'):nodes.append(node)
        if isinstance(node,ast.ClassDef) and node.name=='Model':
            node.bases=[];node.body=[x for x in node.body if isinstance(x,ast.FunctionDef) and x.name in ('resize_image','infer')];nodes.append(node)
    module=types.ModuleType('_v613add_original_dojo_lingbot')
    module.__dict__.update(np=np,torch=torch,Tensor=Tensor,Image=Image,Union=Union,time=time,LingbotVlaPolicy=native.LingbotVlaPolicy)
    for name in ('Normalizer','prepare_state','prepare_images','prepare_language'):module.__dict__[name]=getattr(transform,name)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),module.__dict__)
    return module

@contextmanager
def original_eager_vision_build(native):
    # Joint VL/action uses FP32 flex attention; vision uses the eager fallback instead of FlashAttention2.
    old=[]
    vision=native.Qwen2_5_VLForConditionalGeneration.__init__.__globals__['Qwen2_5_VisionTransformerPretrainedModel']
    for cls in (native.Qwen2_5_VLForConditionalGeneration,native.Qwen2ForCausalLM,vision):
        method=cls._from_config.__func__;old.append((cls,cls.__dict__.get('_from_config')))
        def build(actual,cfg,*args,_method=method,**kwargs):
            kwargs.pop('use_flash_attention_2',None);cfg._attn_implementation='eager'
            if hasattr(cfg,'vision_config'):cfg.vision_config._attn_implementation='eager'
            return _method(actual,cfg,*args,**kwargs)
        cls._from_config=classmethod(build)
    try:yield
    finally:
        for cls,method in old:
            if method is None:delattr(cls,'_from_config')
            else:cls._from_config=method

def construct():
    import yaml
    from safetensors import safe_open
    native,transform,Config,AutoConfig,AutoProcessor=imports();outer=original_outer(native,transform)
    released=json.loads((BASE/'config.json').read_text());recipe=yaml.safe_load((CODE/'configs/vla/robotwin_load20000h.yaml').read_text())
    fields=Config.__dataclass_fields__;config=Config(**{k:v for k,v in released.items() if k in fields})
    # Disabled optional branches absent from the 1555 released keys.
    defaults=dict(enable_expert_vision=False,expert_vision_type=None,split_gate_liner=False,nosplit_gate_liner=False,separate_time_proj=False,final_norm_adanorm=False,norm_qkv=False,use_lm_head=False,vlm_causal=False)
    for key,value in defaults.items():setattr(config,key,value)
    for key,value in {**recipe['model'],**recipe['train']}.items():setattr(config,key,getattr(config,key,value))
    config.tokenizer_path=str(PROCESSOR);config.attention_implementation='flex'
    outer.merge_qwen_config(config,AutoConfig.from_pretrained(str(PROCESSOR),local_files_only=True))
    torch.manual_seed(42);torch.cuda.manual_seed_all(42);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    from accelerate import init_empty_weights
    from transformers.modeling_utils import no_init_weights
    started=time.time()
    with original_eager_vision_build(native),no_init_weights(),init_empty_weights(include_buffers=False):policy=outer.LingBotVlaInferencePolicy(config,tokenizer_path=str(PROCESSOR),eval=True)
    expected=policy.state_dict();state={}
    with safe_open(str(BASE/'model.safetensors'),framework='pt',device='cpu') as stream:
        actual=set(stream.keys())
        if actual!=set(expected):raise RuntimeError(('LingBot V1 full native key mismatch',sorted(actual-set(expected))[:20],sorted(set(expected)-actual)[:20]))
        for key in stream.keys():
            value=stream.get_tensor(key)
            if value.shape!=expected[key].shape:raise RuntimeError(('LingBot V1 shape',key,tuple(value.shape),tuple(expected[key].shape)))
            state[key]=value.to(device='cuda',dtype=torch.bfloat16)
    loaded=policy.load_state_dict(state,strict=True,assign=True);del state,expected
    policy.cuda().eval().requires_grad_(False)
    if any(p.is_meta for p in policy.parameters()):raise RuntimeError('LingBot parameter remains meta')
    stats_path=CODE/'assets/norm_stats/robodojo_sim_arx_x5.json'
    stats=json.loads(stats_path.read_text())['norm_stats']
    policy.normalizer=transform.Normalizer(stats,from_file=True,data_type='robotwin',norm_type={'observation.state':'bounds_99_woclip','action':'bounds_99_woclip'})
    policy.feature_transform=None
    processor=AutoProcessor.from_pretrained(str(PROCESSOR),padding_side='right',trust_remote_code=True,local_files_only=True)
    wrapper=outer.Model();wrapper.vla=policy;wrapper.config=config;wrapper.data_config=types.SimpleNamespace(**recipe['data'])
    wrapper.language_tokenizer=processor.tokenizer;wrapper.image_processor=processor.image_processor
    wrapper.joint_max_dim=75;wrapper.action_dim=14;wrapper.chunk_size=50;wrapper.use_depth_align=False;wrapper.use_bf16=True;wrapper.use_fp32=False
    receipt=dict(status='strict_restore_passed',model_id=56,source_revision=SOURCE_REV,weight_revision=WEIGHT_REV,source_repo='Robbyant/lingbot-vla-4b',source_role='V1 20000h robot-action pretraining, no depth',
        strict_keys=len(actual),strict_missing=list(loaded.missing_keys),strict_unexpected=list(loaded.unexpected_keys),native_new_modules=[],partial_reinit=False,
        source_bytes=(BASE/'model.safetensors').stat().st_size,parameter_dtype='original releasedFP32 to original deploymentBF16',configuration=dict(vars(config)),
        normalization=str(stats_path),normalization_scope='author published exact Dojo arx_x5 grouped joint12+gripper2, original robotwin interleave6+1+6+1 bounds99 without clipping',
        attention='original FP32 flex joint VLA forward; original eager Qwen2.5 vision fallback in place of unavailable optional FlashAttention2',actual_torch=torch.__version__,actual_cuda=torch.version.cuda,
        original_Lerobot_revision='0cf864870cf29f4738d3ade893e6fd13fbd7cdb5',transformers_version='4.51.3',V2_parameters_loaded=False,target_weights_loaded=False,seconds=time.time()-started)
    # Config contains the genuine HF vision config object.
    receipt['configuration']={k:(v.to_dict() if hasattr(v,'to_dict') else str(v) if not isinstance(v,(str,int,float,bool,list,tuple,dict,type(None))) else v) for k,v in receipt['configuration'].items()}
    gc.collect();torch.cuda.empty_cache()
    return policy,wrapper,receipt

class Capture:
    def __init__(self,owner):
        self.owner=owner;self.horizon=50;self.nodes=[];self.noises=[];self.layers=owner.policy.model.qwenvl_with_expert.qwen_expert.model.layers
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.H=None;core=self.owner.policy.model;method=core.predict_velocity
        def hidden(module,args):self.H=args[0].detach().clone()
        handle=core.action_out_proj.register_forward_pre_hook(hidden)
        def call(state,prefix_pad_masks,past_key_values,x_t,expert_imgs,timestep):
            x=x_t.detach().clone();t=timestep.detach().clone()
            if not self.noises:self.noises.append(x.clone())
            y=method(state,prefix_pad_masks,past_key_values,x_t,expert_imgs,timestep)
            self.nodes.append(dict(g=len(self.nodes),x=x,t=t,H=self.H,Y=y.detach().clone()));return y
        core.predict_velocity=call
        try:yield self
        finally:core.predict_velocity=method;handle.remove()
    def clean_estimate(self,node):return node['x'].float()-node['t'].float().reshape(-1)[0]*node['Y'].float()

class Native:
    prefix_without_wrapper_safe=True
    def __init__(self,mid=56,bench='robodojo',board=None):
        if (mid,bench,board)!=(56,'robodojo',None):raise ValueError('LingBot V1 Dojo56 required')
        self.policy,self.wrapper,receipt=construct();self.model=self.policy;self.adapter=self;self.hidden=Capture(self)
        self.mid=mid;self.bench=self.benchmark=bench;self.init_path=BASE;self.checkpoint=str(BASE/'model.safetensors');self._prepared_key=None;self._prepared=None
        self._cache_enabled=False;self._prefix_embeddings=None;self._prefix_kv=None
        core=self.policy.model;embed=core.embed_prefix;joint=core.qwenvl_with_expert;forward=joint.forward
        def embedding(*args,**kwargs):
            if not self._cache_enabled:return embed(*args,**kwargs)
            if self._prefix_embeddings is None:self._prefix_embeddings=embed(*args,**kwargs)
            return self._prefix_embeddings
        def prefix_forward(*args,**kwargs):
            if not self._cache_enabled or not kwargs.get('fill_kv_cache',False):return forward(*args,**kwargs)
            if self._prefix_kv is None:self._prefix_kv=forward(*args,**kwargs)
            return self._prefix_kv
        core.embed_prefix=embedding;joint.forward=prefix_forward
        self.init_scope='action_pretrained_base: LingBot-VLA V1 4B (1555 tensors)'
        self.contract=dict(model_id=56,benchmark=bench,base_stage='action_pretrained_base',partial_reinit=False,native_horizon=50,native_action_channels=75,effective_channels=list(range(14)),padding_channels=list(range(14,75)),
            H_width=768,H_module='model.action_out_proj input',H_position='last original Qwen2 expert final norm action50 slots immediately before original75-channel projection',
            NFE=10,prediction_type='flow_derivative',time_direction='noise1_to_clean0',alpha='1-t',sigma='t',U_formula='x-t*Y',Q_component_names=['action_initial_noise'],action_Q_component_index=0,
            complete_Q='original CUDA BF16 normal draw full[1,50,75], including original padded action slots',requires_history=False,
            input='exact original Model.infer/resize_image/prepare_images/prepare_language/prepare_state; original PILBILINEAR224sq, Qwen2.5 image processor, bos/newline72token prompt, joint14 padded75',
            normalization=receipt['normalization'],normalization_scope=receipt['normalization_scope'],native_precision=receipt['parameter_dtype'],native_attention=receipt['attention'],
            source_revision=SOURCE_REV,source_weight_revision=WEIGHT_REV,source_checkpoint='Robbyant/lingbot-vla-4b/model.safetensors',V2_parameters_loaded=False,target_weights_loaded=False,
            caching='only original embed_prefix and fill_kv_cache=True prefix output for one complete frozenO; original predict_velocity only reads cached prefix; original uninstrumented full path bypasses caches')
        
    def prepare(self,item):
        key=item['metadata']['observation_id']
        if key==self._prepared_key:return self._prepared
        images=item['decoded_images'];value={target:images[cam].detach().cpu().permute(1,2,0).contiguous().numpy() for target,cam in [('observation.images.cam_high','cam_head'),('observation.images.cam_left_wrist','cam_left_wrist'),('observation.images.cam_right_wrist','cam_right_wrist')]}
        value['observation.state']=item['states']['joint'].detach().cpu().float().numpy();value['task']=str(item['metadata']['instruction'])
        self._prepared_key=key;self._prepared=value;self._prefix_embeddings=None;self._prefix_kv=None;return value
    def run(self,item,seed,capture=True):
        observation={k:v.copy() if hasattr(v,'copy') else v for k,v in self.prepare(item).items()}
        torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed));self._cache_enabled=bool(capture)
        try:
            with torch.inference_mode():
                if capture:
                    with self.hidden.capture():out=self.wrapper.infer(observation)
                else:out=self.wrapper.infer(observation)
            result=torch.from_numpy(out['action']).unsqueeze(0).cuda();self.last_native_output=result.detach().clone()
            return result,{},list(self.hidden.nodes),list(self.hidden.noises)
        finally:self._cache_enabled=False
