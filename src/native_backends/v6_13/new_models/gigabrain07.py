from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""Released GigaBrain-0.7 action base with its official RoboTwin representation."""
from contextlib import contextmanager
import importlib.machinery
import json
from pathlib import Path
import sys
import types
import torch

CACHE=Path(str(_assets/'paired'))
CODE=CACHE/'code/gigamodels';BASE=CACHE/'models/gigabrain07'
RECIPE=CACHE/'models/gigabrain07_twin_recipe'
PROCESSOR=CACHE/'models/paligemma2_processor'

class _NativeSampleComplete(Exception):
    """Leave the official pipeline before its unrelated physical decoder."""

def imports():
    sys.path[:0]=[str(_assets/'generation/runtime/xr1_deps'),str(CODE)]
    # Import inference modules directly to avoid optional world-model/downloader imports.
    for name in ('giga_models','giga_models.models','giga_models.models.vla','giga_models.utils','giga_models.pipelines','giga_models.pipelines.vla'):
        if name not in sys.modules:
            module=types.ModuleType(name);module.__path__=[str(CODE/name.replace('.','/'))]
            module.__spec__=importlib.machinery.ModuleSpec(name,loader=None,is_package=True);sys.modules[name]=module
    from giga_models.models.vla.giga_brain_0.modeling_giga_brain_0 import GigaBrain07Policy
    from giga_models.pipelines.vla.giga_brain_0.pipeline_giga_brain_0 import GigaBrain07Pipeline
    return GigaBrain07Policy,GigaBrain07Pipeline

def build(device='cuda'):
    Policy,Pipeline=imports()
    config=json.loads((BASE/'config.json').read_text());config={k:v for k,v in config.items() if not k.startswith('_')}
    from transformers.modeling_utils import no_init_weights
    with torch.device(device),no_init_weights():policy=Policy(**config)
    return policy,Pipeline

class Capture:
    def __init__(self,owner):
        self.owner=owner;self.nodes=[];self.noises=[];self.horizon=50
        self.layers=owner.policy.paligemma_with_expert.layers
    def select(self,value):return value[:,-50:]
    def select_depth(self,value):
        # Original joint Gemma2 block returns (two_stream_hidden, K, V).
        # Prefix-only calls contain language and no action stream.
        action=value[0][1]
        return self.select(action) if isinstance(action,torch.Tensor) else None
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.live_h=None
        policy=self.owner.policy;denoise=policy.denoise_step;noise=policy.sample_noise
        def draw(*a,**kw):
            value=noise(*a,**kw);self.noises.append(value.detach().clone());return value
        def h(module,args):self.live_h=args[0].detach().clone()
        handle=policy.action_out_proj.register_forward_pre_hook(h)
        def step(prefix_pad_masks,past_key_values,x_t,timestep,emb_ids):
            x=x_t.detach().clone();t=timestep.detach().clone()
            y=denoise(prefix_pad_masks,past_key_values,x_t,timestep,emb_ids)
            self.nodes.append(dict(g=len(self.nodes),t=t,x=x,H=self.live_h,Y=y.detach().clone()))
            return y
        policy.sample_noise=draw;policy.denoise_step=step
        try:yield self
        finally:policy.sample_noise=noise;policy.denoise_step=denoise;handle.remove()
    def clean_estimate(self,node):return node['x'].float()-node['t'].float().reshape(-1)[0]*node['Y'].float()

class Native:
    def __init__(self,mid=28,bench='robotwin'):
        if mid!=28 or bench!='robotwin':raise ValueError('GigaBrain-0.7 currently uses its published RoboTwin14 profile')
        from ..core import bootstrap
        bootstrap();self.policy,Pipeline=build('cuda')
        from safetensors.torch import load_file
        expected=set(self.policy.state_dict());loaded=set();files=[]
        for path in sorted(BASE.glob('diffusion_pytorch_model-*.safetensors')):
            state=load_file(str(path),device='cuda',backend='pread')
            if loaded.intersection(state) or set(state)-expected:raise RuntimeError(('Giga native base key identity',sorted(set(state)-expected)[:20]))
            result=self.policy.load_state_dict(state,strict=False)
            if result.unexpected_keys:raise RuntimeError('Giga unexpected tensor names')
            loaded.update(state);files.append(dict(path=str(path),bytes=path.stat().st_size,mtime=path.stat().st_mtime));del state
        # Official diffusers serialization may elide the tied language head.
        tied={'paligemma_with_expert.lm_head.weight','paligemma_with_expert.embed_tokens.weight'}
        missing=expected-loaded
        if missing and not (missing<=tied and bool(tied&loaded)):raise RuntimeError(('Giga missing base tensors',sorted(missing)))
        self.policy.paligemma_with_expert.tie_weights()
        self.policy.to(dtype=torch.bfloat16).eval().requires_grad_(False)
        noise_mask=torch.zeros(32,device='cuda',dtype=torch.bool);noise_mask[:14]=True
        self.policy.set_action_denoise_mask(noise_mask)
        stats=json.loads((RECIPE/'norm_stats.json').read_text())['norm_stats']
        delta=[True]*6+[False]+[True]*6+[False,False,False]
        self.pipeline=Pipeline(model_path=str(BASE),tokenizer_model_path=str(PROCESSOR),fast_tokenizer_path='',embodiment_id=0,state_norm_stats=stats['observation.state'],action_norm_stats=stats['action'],delta_mask=delta,original_action_dim=14,discrete_state_input=False,encode_sub_task_input=False,enable_control_mode_token=True,control_mode_override='joint',enable_end_effector_token=True,delta_mask_selector='robot_type',robot_type='agilex_cobot_magic',resize_imgs_with_padding=(224,224),prompt_max_length=120,policy=self.policy).to('cuda')
        if self.pipeline.prompt_tokenizer_transform.propri_token_id!=self.policy.propri_token_id:raise RuntimeError('Giga proprio token identity')
        self.mid=mid;self.bench=bench;self.adapter=self;self.model=self.policy;self.checkpoint=str(BASE);self.init_path=BASE
        self.init_scope='action_pretrained_base: GigaBrain-0.7-3.5B-Base'
        self.contract=dict(model_id=mid,benchmark=bench,base_stage='action_pretrained_base',native_horizon=50,native_action_channels=32,effective_channels=list(range(14)),padding_channels=list(range(14,32)),H_width=1024,H_module='action_out_proj input',H_position='original final expert adaptive RMS normalization, before embodiment-specific affine decoder',depth_tap='actual Gemma2 joint block output stream1 action suffix; language-only prefix excluded',native_NFE=10,NFE=10,prediction_type='flow_derivative',time_direction='noise1_to_clean0',U_formula='x-t*Y',alpha='1-t',sigma='t',source_revision='2936d6f263279a58d4f9153b2efa597812c194cb',code_revision='eb8da91c490a8b36f315acb1638f123fb41bef56',recipe_revision='3de7c7e60e5779d016c8f148eed19c4b99cd2a95',embodiment_id=0,precision='official BF16 complete policy',normalization='published RoboTwin14 quantile statistics and proprio_anchor clip; native pad32; no current-query fitting',noise_contract='full original random50x32 retained in Q; official server zeros inactive14:32 before first native NFE',camera_order=['cam_head','cam_left_wrist','cam_right_wrist'],tokenizer_source='authorized AI-ModelScope mirror of original PaliGemma2-3B-PT-224 tokenizer and processor only',last_native_output_identity='normalized_native_action32',weights_strictly_restored=True)
        self.initialization=dict(source_checkpoint=str(BASE),files=files,loaded_tensors=len(loaded),tied_tensors_omitted=sorted(missing),target_weights_loaded=False,normalization_source=str(RECIPE/'norm_stats.json'),native_recipe=str(RECIPE/'inference_config.json'),processor=str(PROCESSOR))
        self.contract['physical_output_decode']='not invoked (normalized 32-dim output)'
        self.hidden=Capture(self)
        
    def run(self,item,seed,capture=True):
        self.last_native_output=None
        # Official RoboTwin client default image_mode='float_native'.
        images={key:item['decoded_images'][cam].float().cuda()/255.0 for key,cam in zip(('observation.images.cam_high','observation.images.cam_left_wrist','observation.images.cam_right_wrist'),('cam_head','cam_left_wrist','cam_right_wrist'))}
        state=item['states']['joint'].float().cuda()
        torch.manual_seed(int(seed));torch.cuda.manual_seed(int(seed))
        sample=self.policy.sample_actions
        def track(*a,**kw):
            out=sample(*a,**kw)
            self.last_native_output=out.detach().clone()
            raise _NativeSampleComplete()
        self.policy.sample_actions=track
        try:
            with torch.no_grad():
                if capture:
                    with self.hidden.capture():self.pipeline(images,item['metadata']['instruction'],state)
                else:self.pipeline(images,item['metadata']['instruction'],state)
        except _NativeSampleComplete:
            pass
        finally:self.policy.sample_actions=sample
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)
