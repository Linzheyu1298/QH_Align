from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""Released GigaBrain-0.7 action base with its official RoboTwin representation."""
from contextlib import contextmanager
import importlib.machinery
import json
from pathlib import Path
import sys
import types
import torch

from . import CACHE
import os
from native_backends.v6_13 import CACHE as PAIRED
CODE=PAIRED/'code/gigamodels';BASE=PAIRED/'models/gigabrain07'
RECIPE=CACHE/'models/gigabrain07_twin_recipe'
PROCESSOR=PAIRED/'models/paligemma2_processor'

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
    def __init__(self,mid=28,bench='robocoliseum',board='instruction'):
        if mid!=28 or bench!='robocoliseum':raise ValueError('GigaBrain-0.7 G2 supplement only')
        self.board=board;self.norm_repeat=0
        norm_board='instruction' if board=='robust' else board
        recipe=CACHE/f'models/gigabrain07_coliseum_{norm_board}_R{self.norm_repeat}'
        effective_width=17 if board=='manip' else 16
        self._state_cache={};self.state_checks={}
        from native_backends.v6_13.core import bootstrap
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
        noise_mask=torch.zeros(32,device='cuda',dtype=torch.bool);noise_mask[:effective_width]=True
        self.policy.set_action_denoise_mask(noise_mask)
        stats_document=json.loads((recipe/'norm_stats.json').read_text());stats=stats_document['norm_stats']
        delta=[True]*7+[False]+[True]*7+[False,True]
        self.pipeline=Pipeline(model_path=str(BASE),tokenizer_model_path=str(PROCESSOR),fast_tokenizer_path='',embodiment_id=1,state_norm_stats=stats['observation.state'],action_norm_stats=stats['action'],delta_mask=delta,original_action_dim=17,discrete_state_input=False,encode_sub_task_input=False,enable_control_mode_token=True,control_mode_override='joint',enable_end_effector_token=True,end_effector_override='gripper',delta_mask_selector='embodiment_id',robot_type='g2a_sim',resize_imgs_with_padding=(224,224),prompt_max_length=120,policy=self.policy).to('cuda')
        from giga_models.pipelines.vla.giga_brain_0.giga_brain_0_utils import ImageTransform
        self.pipeline.image_transform=ImageTransform(is_train=False,resize_imgs_with_padding=(224,224),present_img_keys=['observation.images.top_head','observation.images.hand_left','observation.images.hand_right'],enable_image_aug=False,vlm_type='paligemma2')
        self.pipeline.set_action_output_dim_mask(noise_mask)
        if self.pipeline.prompt_tokenizer_transform.propri_token_id!=self.policy.propri_token_id:raise RuntimeError('Giga proprio token identity')
        self.mid=mid;self.bench=bench;self.adapter=self;self.model=self.policy;self.checkpoint=str(BASE);self.init_path=BASE
        self.init_scope='action_pretrained_base: GigaBrain-0.7-3.5B-Base'
        self.contract=dict(model_id=mid,benchmark=bench,base_stage='action_pretrained_base',native_horizon=50,native_action_channels=32,effective_channels=list(range(effective_width)),padding_channels=list(range(effective_width,32)),H_width=1024,H_module='action_out_proj input',H_position='original final expert adaptive RMS normalization, before embodiment-specific affine decoder',depth_tap='actual Gemma2 joint block output stream1 action suffix; language-only prefix excluded',native_NFE=10,NFE=10,prediction_type='flow_derivative',time_direction='noise1_to_clean0',U_formula='x-t*Y',alpha='1-t',sigma='t',source_revision='2936d6f263279a58d4f9153b2efa597812c194cb',code_revision='eb8da91c490a8b36f315acb1638f123fb41bef56',recipe_revision='3de7c7e60e5779d016c8f148eed19c4b99cd2a95',embodiment_id=1,precision='official BF16 complete policy',normalization='G2 calibration quantiles with proprio_anchor clipping, padded to 32',noise_contract='full original random50x32 retained in Q; official mask zeros inactive action channels before first NFE',camera_order=['cam_head','cam_left_wrist','cam_right_wrist'],tokenizer_source='authorized AI-ModelScope mirror of original PaliGemma2-3B-PT-224 tokenizer and processor only',last_native_output_identity='normalized_native_action32',weights_strictly_restored=True)
        self.initialization=dict(source_checkpoint=str(BASE),files=files,loaded_tensors=len(loaded),tied_tensors_omitted=sorted(missing),target_weights_loaded=False,normalization_source=str(recipe/'norm_stats.json'),native_recipe=str(CACHE/'code/giga-brain-0/configs/robocoliseum_posttrain_release/platform_eval/robocoliseum_challenge_policy.py'),processor=str(PROCESSOR))
        self.contract.update(board=board,norm_source=stats_document['norm_source'],state_action_stats_source=str(recipe/'norm_stats.json'),normalization_original_published=False,state_input_mode='proprio_anchor',observation_memory_size=1,model_state_width=32,original_G2_state_width=17,recipe_revision='5f450a9d3368876ddb6e4b5bd7134afba1801fb9',norm_repeat=self.norm_repeat)
        self.contract.update(norm_calibration_board=norm_board,norm_applied_observation_board=board,
            robust_norm_policy='G2 instruction calibration reused for robust board' if board=='robust' else None)
        self.contract['physical_output_decode']='not invoked (normalized 32-dim output)'
        self.hidden=Capture(self)
        
    def run(self,item,seed,capture=True):
        self.last_native_output=None
        # Uses the three source camera frames.
        images={key:item['decoded_images'][cam].float().cuda()/255.0 for key,cam in zip(('observation.images.top_head','observation.images.hand_left','observation.images.hand_right'),('cam_head','cam_left_wrist','cam_right_wrist'))}
        state=self.source_state17(item)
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
                    with self.hidden.capture():self.pipeline(images,item['metadata']['instruction'],state,is_body_moving=self.board=='manip')
                else:self.pipeline(images,item['metadata']['instruction'],state,is_body_moving=self.board=='manip')
        except _NativeSampleComplete:
            pass
        finally:self.policy.sample_actions=sample
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)

    def source_state17(self,item):
        import pyarrow.parquet as pq
        metadata=item['metadata'];key=(metadata['source_episode_id'],metadata['source_frame'])
        if key in self._state_cache:return self._state_cache[key]
        if 'native_G2_state21' in item:
            online21=item['native_G2_state21'].to(device='cuda',dtype=torch.float32)
            order=torch.tensor(list(range(7))+[14]+list(range(7,14))+[15,20],device='cuda')
            state=online21.index_select(0,order)
            self.state_checks[metadata['observation_id']]=dict(source=metadata.get('native_state21_source','actual official native request'),source_state_dim=21,
                online21=online21.tolist(),online17=state.tolist(),offline109_route='unavailable for online observations',
                gripper_units=metadata.get('native_state21_gripper_contract','official native G2 label_state_crsb: raw finger angle multiplied by -1'),source_frame=metadata['source_frame'])
            self._state_cache[key]=state;return state
        path=Path(metadata['low_dim_file']);info=json.loads((Path(metadata['existing_root'])/'meta/info.json').read_text())
        fields=info['features']['observation.state']['field_descriptions']
        table=pq.read_table(path,columns=['observation.state'])
        raw=torch.tensor(table['observation.state'][metadata['source_frame']].as_py(),device='cuda',dtype=torch.float32)
        arms=fields['state/joint/position']['indices'];left=fields['state/left_effector/position']['indices'];right=fields['state/right_effector/position']['indices'];waist=fields['state/waist/position']['indices']
        offline=raw[arms[:7]+left+arms[7:]+right+waist[-1:]]
        online21=raw[arms+left+right+waist]
        online17=online21[torch.tensor(list(range(7))+[14]+list(range(7,14))+[15,20],device='cuda')]
        if not torch.equal(offline,online17):raise RuntimeError('offline109 and online21 G2 state routes differ')
        norm0=self.pipeline.state_normalize_transform(offline,embodiment_id=1).clamp(-1,1)
        norm1=self.pipeline.state_normalize_transform(online17,embodiment_id=1).clamp(-1,1)
        if not torch.equal(norm0,norm1):raise RuntimeError('two source G2 state normalization routes differ')
        self.state_checks[metadata['observation_id']]=dict(source_state_dim=raw.numel(),offline17=offline.tolist(),online21=online21.tolist(),online17=online17.tolist(),normalized17=norm0.tolist(),routes_exact=True,waist_source_index=waist[-1],joint_indices=arms,gripper_indices=left+right,source_frame=metadata['source_frame'])
        self._state_cache[key]=offline;return offline
