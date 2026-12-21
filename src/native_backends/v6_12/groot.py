"""Pinned RoboDojo GR00T N1.7 source and action contracts.

The serialized processor defines 16 valid relative-action steps in a 40-step head.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import types
import contextlib
import random
import re
import torch
import torch.nn.functional as F
from .common import DATA,DELIVERY,ROOT,pq

PREVIOUS=DATA/'shared'
SOURCE=ROOT/'sources/XPolicyLab/policy/GR00T_N17/gr00t_n17'
BASE=PREVIOUS/'assets/weights/GR00T_N1.7/2fc962b973bccdd5d8ce4f67cc63b264d6886495'


def native_imports():
    sys.path[:0]=[str(PREVIOUS/'assets/runtime/groot17_deps'),str(SOURCE)]
    for name,relative in [('gr00t','gr00t'),('gr00t.model','gr00t/model')]:
        if name not in sys.modules:
            package=types.ModuleType(name);package.__path__=[str(SOURCE/relative)]
            sys.modules[name]=package
    from gr00t.model.gr00t_n1d7 import gr00t_n1d7 as native
    from gr00t.model.modules.qwen3_backbone import Qwen3Backbone
    from transformers import AutoConfig,Qwen3VLForConditionalGeneration
    local=DATA/'foundation/assets/components/cosmos_processor'
    processor_receipt=dict(path=str(local))

    class LocalQwen(Qwen3Backbone):
        """Construct the native backbone from local config, then restore all weights."""
        def __init__(self,model_name,tune_llm=False,tune_visual=False,select_layer=-1,
                reproject_vision=False,use_flash_attention=False,projector_dim=-1,
                load_bf16=False,tune_top_llm_layers=0,trainable_params_fp32=False,
                transformers_loading_kwargs=None):
            torch.nn.Module.__init__(self)
            assert Path(model_name)==local and not reproject_vision
            config=AutoConfig.from_pretrained(local,local_files_only=True)
            config._attn_implementation='sdpa'
            for name in ('text_config','vision_config'):getattr(config,name)._attn_implementation='sdpa'
            self.model=Qwen3VLForConditionalGeneration(config)
            if load_bf16:self.model.to(dtype=torch.bfloat16)
            self.model.eval()
            while len(self.model.language_model.layers)>select_layer:self.model.language_model.layers.pop(-1)
            self.select_layer=select_layer
            self.set_trainable_parameters(tune_llm,tune_visual,tune_top_llm_layers)
    native.get_backbone_cls=lambda config:LocalQwen
    return native,local,processor_receipt


def published_processor():
    result={key:json.loads((DELIVERY/f'eval_config_m05_s2__{key}_json.json').read_text())
            for key in ('config','processor_config','statistics','embodiment_id')}
    kwargs=result['processor_config']['processor_kwargs']
    modality=kwargs['modality_configs']['new_embodiment']
    assert modality['action']['delta_indices']==list(range(16))
    assert modality['action']['modality_keys']==['left_arm','right_arm']
    assert all(c['rep']=='RELATIVE' and c['type']=='NON_EEF' for c in modality['action']['action_configs'])
    assert kwargs['use_relative_action'] and kwargs['use_percentiles'] and not kwargs['use_mean_std']
    assert result['config']['action_horizon']==kwargs['max_action_horizon']==40
    assert modality['video']['modality_keys']==['front','left_wrist','right_wrist']
    result['valid_horizon']=16
    return result


class GrootConfig:
    optimizer_grad_clip_norm=1.
    def get_optimizer_preset(self):
        class Preset:
            def build(self,parameters):
                return torch.optim.AdamW(list(parameters),lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=1e-5,fused=True)
        return Preset()
    def get_scheduler_preset(self):
        from .pi import PiConfig
        return PiConfig().get_scheduler_preset()


@contextlib.contextmanager
def fixed_window_noise(seeds,horizon=40,width=132):
    """Replace the initial normal draw, preserving dtype and shape."""
    original=torch.randn;calls=[]
    def normal(*args,**kwargs):
        shape=kwargs.get('size',args[0] if len(args)==1 else args)
        if tuple(shape)==(len(seeds),horizon,width):
            calls.append(True)
            return torch.stack([original((horizon,width),device=kwargs['device'],dtype=kwargs['dtype'],
                generator=torch.Generator(device=kwargs['device']).manual_seed(int(seed))) for seed in seeds])
        return original(*args,**kwargs)
    torch.randn=normal
    try:
        yield
        assert len(calls)==1,('native evaluation normal draw count changed',len(calls))
    finally:torch.randn=original


class GrootBranch:
    def __init__(self,origin,eval_root,microbatch=8,install=True):
        assert origin in ('base','eval') and microbatch in (1,2,4,8)
        os.environ['NO_ALBUMENTATIONS_UPDATE']='1'
        self.origin=origin;self.microbatch=microbatch;self.config=GrootConfig()
        self.horizon=16;self.native_head_horizon=40;self.action_width=14;self.action_mode='joint'
        self.action_contract_id='arx_x5_joint14_25Hz_physical'
        self.native_action_contract_id='gr00t_n17_action_head40x132_normalized_new_embodiment10'
        self.native_dimension_mask=[True]*14+[False]*118
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        model,native_config,processor_source=construct_empty('native_head',device='cuda:0')
        # Deployment casts the model to BF16; zero-output adapter tensors use FP32.
        model.requires_grad_(False).to(dtype=torch.bfloat16)
        self.init_path=Path(eval_root) if origin=='eval' else BASE
        from safetensors.torch import load_file
        expected=set(model.state_dict());loaded=set()
        for path in sorted(self.init_path.glob('model-*.safetensors')):
            values=load_file(str(path),device='cuda:0')
            assert not loaded&set(values) and set(values)<=expected
            result=model.load_state_dict(values,strict=False)
            assert not result.unexpected_keys
            loaded.update(values);del values
        assert loaded==expected,(sorted(expected-loaded)[:10],sorted(loaded-expected)[:10])
        self.policy=model;self.processor=model.collator.processor
        publication=published_processor();self.publication=publication
        self.embodiment=int(publication['embodiment_id']['new_embodiment'])
        assert self.embodiment==10
        self.statistics={}
        stats=publication['statistics']['new_embodiment']
        for key in ('state','relative_action'):
            # set_statistics() overrides relative-action bounds with the published min/max dict,
            # while state retains q01/q99.
            native_fields=('q01','q99') if key=='state' else ('min','max')
            self.statistics[key]={bound:torch.cat([torch.tensor(stats[key][arm][field],device='cuda:0',dtype=torch.float64)
                for arm in ('left_arm','right_arm')],-1) for bound,field in zip(('low','high'),native_fields)}
        assert self.statistics['state']['low'].shape==(14,)
        assert self.statistics['relative_action']['low'].shape==(16,14)
        from gr00t.model.gr00t_n1d7.image_augmentations import build_image_transformations_albumentations
        options=publication['processor_config']['processor_kwargs']
        self.train_images,self.eval_images=build_image_transformations_albumentations(**{key:options[key] for key in
            ('image_target_size','image_crop_size','random_rotation_angle','color_jitter_params','shortest_image_edge','crop_fraction')})
        self.augmentation_rng=torch.Generator().manual_seed(8172026+2026)
        self.initialization=dict(native_source=str(SOURCE),source_revision='e08ba78888b233b77ed2bb2d92886a52360a1081',
            base_revision='2fc962b973bccdd5d8ce4f67cc63b264d6886495',strict_source_entries=len(expected),
            processor=publication,auxiliary_processor_source=processor_source,
            action_encoding='all14 components relative to current raw joint state, including both grippers; native override uses published per-step relative MIN/MAX; state uses q01/q99;16 valid timesteps; native head40',
            precision='complete immutable native model BF16 as official deployment; FP32 zero-output LoRA parameters and optimizer; physical predictionsFP32',
            optimizer='AdamW fused lr1e-4 betas.9/.999 eps1e-8 wd1e-5; warmup32 cosine to1e-5 at512; clip1',
            microbatch=microbatch,adaptation_seed=2026,augmentation_seed=8172026+2026,
            augmentation='native Albumentations training geometry/color replay across all3views and processor state_dropout.2; native head state_dropout.2',
            noise='BF16 normal draw with fixed generator/window, shape 40x132')
        self.trainable={};self.snapshot={};self.optimizer=None
        if install:self.install_low_rank()

    def install_low_rank(self):
        from .lora import install_head_low_rank
        assert not self.trainable
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        info=install_head_low_rank(self.policy,rank=8,alpha=16)
        self.initialization['low_rank']=info
        self.trainable={n:p for n,p in self.policy.named_parameters() if p.requires_grad}
        assert sum(p.numel() for p in self.trainable.values())==13829120
        assert all(n.endswith(('lora_a','lora_b')) for n in self.trainable)
        self.snapshot={n:p.detach().to('cpu',copy=True).pin_memory() for n,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone(),
            'augmentation':self.augmentation_rng.get_state().clone()}
        self.reset()

    def reset(self):
        self.optimizer=None
        with torch.no_grad():
            for name,p in self.trainable.items():p.copy_(self.snapshot[name],non_blocking=True);p.grad=None
        torch.cuda.synchronize()
        torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.augmentation_rng.set_state(self.original_rng['augmentation'])
        self.optimizer=self.config.get_optimizer_preset().build(self.trainable.values())
        assert not self.optimizer.state
        self.scheduler=self.config.get_scheduler_preset().build(self.optimizer,512)

    def normalize(self,value,kind):
        low,high=(self.statistics[kind][field] for field in ('low','high'))
        valid=~torch.isclose(low,high,rtol=1e-5,atol=1e-8)
        # Native zeros_like preserves state FP32, while JointPose first casts
        # both operands to FP64 and returns FP64 relative actions. Preserve
        # that cast boundary before the subsequent multiply/subtract.
        fraction=((value.double()-low)/torch.where(valid,high-low,1)).to(value.dtype)
        result=torch.where(valid,2*fraction-1,0)
        return result.clamp(-1,1)

    def decode(self,value,state):
        low,high=(self.statistics['relative_action'][field] for field in ('low','high'))
        return (((value[:,:16,:14].double().clamp(-1,1)+1)/2)*(high-low)+low+state[:,None,:].double()).float()

    def batch(self,samples,training):
        from PIL import Image
        import numpy as np
        from gr00t.model.gr00t_n1d7.image_augmentations import apply_with_replay
        groups=[]
        for start in range(0,len(samples),self.microbatch):
            current_samples=samples[start:start+self.microbatch]
            texts=[];images=[];drop=[]
            for item in current_samples:
                pictures=[Image.fromarray(item['decoded_images'][camera].permute(1,2,0).contiguous().numpy())
                    for camera in ('cam_head','cam_left_wrist','cam_right_wrist')]
                if training:
                    seed=int(torch.randint(2**32-1,(1,),generator=self.augmentation_rng))
                    previous_numpy=np.random.get_state();previous_python=random.getstate()
                    try:
                        np.random.seed(seed);random.seed(seed)
                        transformed,_=apply_with_replay(self.train_images,pictures)
                    finally:np.random.set_state(previous_numpy);random.setstate(previous_python)
                    drop.append(bool(torch.rand((),generator=self.augmentation_rng)<.2))
                else:transformed,_=apply_with_replay(self.eval_images,pictures);drop.append(False)
                pictures=[Image.fromarray(value.permute(1,2,0).contiguous().numpy()) for value in transformed]
                language=re.sub(r'[^\w\s]','',item['metadata']['instruction'].lower())
                conversation=[{'role':'user','content':[*[{'type':'image','image':picture} for picture in pictures],{'type':'text','text':language}]}]
                texts.append(self.processor.apply_chat_template(conversation,tokenize=False,add_generation_prompt=False));images.extend(pictures)
            encoded=self.processor(text=texts,images=images,return_tensors='pt',padding=True)
            current={k:v.to('cuda:0',dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) for k,v in encoded.items()}
            state=torch.stack([item['states']['joint'] for item in current_samples]).to('cuda:0')
            normalized=self.normalize(state,'state');normalized[torch.tensor(drop,device='cuda:0')]=0
            current['state']=F.pad(normalized,(0,118))[:,None].to(torch.bfloat16)
            current['embodiment_id']=torch.full((len(state),),self.embodiment,device='cuda:0',dtype=torch.long)
            if training:
                raw_actions=torch.stack([item['actions']['joint'][:16] for item in current_samples]).to('cuda:0')
                action=self.normalize(raw_actions.double()-state[:,None,:].double(),'relative_action')
                current['action']=F.pad(action,(0,118,0,24)).to(torch.bfloat16)
                current['action_mask']=F.pad(torch.ones_like(action),(0,118,0,24)).to(torch.bfloat16)
            else:
                current['action_mask']=F.pad(torch.ones((len(state),16),device='cuda:0'),(0,24)).to(torch.bfloat16)
            groups.append(dict(inputs=current,physical_state=state,size=len(state)))
        return dict(groups=groups,size=len(samples))

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.policy.eval();out=[];native_chunks=[];start=0
        if seeds is None:seeds=[int(seed)+i for i in range(batch['size'])]
        for group in batch['groups']:
            stop=start+group['size']
            with fixed_window_noise(seeds[start:stop]):
                prediction=self.policy.get_action(group['inputs']).action_pred.float()
            native_chunks.append(prediction)
            out.append(self.decode(prediction,group['physical_state']));start=stop
        self.last_native_chunk=torch.cat(native_chunks,0).float()
        return torch.cat(out,0).float()


def construct_empty(profile='native_head',device='meta'):
    """Build an exact native architecture without fetching auxiliary weights."""
    assert profile in ('native_head','native_projector_vlln')
    native,local,processor_receipt=native_imports()
    config=native.Gr00tN1d7Config.from_pretrained(BASE,local_files_only=True)
    config.model_name=str(local);config.tune_llm=False;config.tune_visual=False;config.tune_top_llm_layers=0
    config.use_flash_attention=False;config.tune_projector=True;config.tune_vlln=True
    config.tune_diffusion_model=profile=='native_head'
    previous=torch.distributions.Distribution._validate_args
    if device=='meta':torch.distributions.Distribution.set_default_validate_args(False)
    try:
        with torch.device(device):model=native.Gr00tN1d7(config,transformers_loading_kwargs={'local_files_only':True})
    finally:torch.distributions.Distribution.set_default_validate_args(previous)
    model.backbone.requires_grad_(False)
    return model,config,processor_receipt


def contract(profile='native_head'):
    from safetensors import safe_open
    model,config,processor_receipt=construct_empty(profile)
    observed={}
    for path in sorted(BASE.glob('model-*.safetensors')):
        with safe_open(path,framework='pt',device='cpu') as source:
            for key in source.keys():
                assert key not in observed
                observed[key]=tuple(source.get_slice(key).get_shape())
    expected={key:tuple(value.shape) for key,value in model.state_dict().items()}
    missing=sorted(expected.keys()-observed.keys());extra=sorted(observed.keys()-expected.keys())
    differences={key:{'native':expected[key],'published':observed[key]}
        for key in expected.keys()&observed.keys() if expected[key]!=observed[key]}
    assert not missing and not extra and not differences,(missing[:8],extra[:8],differences)
    processor=published_processor()
    trainable={n:list(p.shape) for n,p in model.named_parameters() if p.requires_grad}
    count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(profile=profile,source_root=str(SOURCE),base_root=str(BASE),
        source_revision='e08ba78888b233b77ed2bb2d92886a52360a1081',
        base_revision='2fc962b973bccdd5d8ce4f67cc63b264d6886495',
        tensor_entries=len(expected),all_published_shapes_exact=True,
        trainable_parameters=count,trainable_tensors=trainable,
        temporary_state_bytes_fp32_5_copies=count*4*5,
        native_head_horizon=40,valid_physical_horizon=16,
        physical_contract='joint14; left7/right7; all14 components relative to current state including grippers; per-time relative-action MIN/MAX after native set_statistics override; state q01/q99;25Hz',
        processor=processor,auxiliary_processor_source=processor_receipt,
        weights_materialized=False,gpu_used=False,formal_recipe_locked=False)
