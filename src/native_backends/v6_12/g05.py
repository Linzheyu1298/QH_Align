"""Pinned complete G0.5 FM model and published RoboDojo grouped action codec."""
from __future__ import annotations
from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
import contextlib,copy,json,os,sys,types
from pathlib import Path
import torch
from .common import ROOT,DATA,DELIVERY,pq
from .lora import LinearLowRank

OLD=DATA/'foundation'
SOURCE=ROOT/'sources/XPolicyLab/policy/G05/G05'
BASE=ROOT/'base_assets/m11/pretrained'
PHYSICAL_SLOTS=(0,1,2,3,4,5,9,10,11,12,13,14,15,19)
PROJECTIONS=('input_proj','output_proj','time_embedding','time_mlp_in','time_mlp_out')


def native_imports():
    os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
    sys.path[:0]=[str(OLD/'runtime/g05_deps'),str(OLD/'runtime/dm0_deps'),str(OLD/'runtime/intern_a1_deps'),str(SOURCE/'src')]
    if 'fla' not in sys.modules:
        fla=types.ModuleType('fla');fla.__path__=[str(OLD/'runtime/fla_core_05/fla'),str(OLD/'runtime/intern15_deps/fla')]
        fla.__version__='0.5.0';sys.modules['fla']=fla
    from g05.models.g05.g05_policy_qwen35 import G05PolicyQwen35
    return G05PolicyQwen35


def target_config(origin,eval_root):
    native_imports()
    from omegaconf import OmegaConf
    from g05.utils.config.config_resolvers import register_default_resolvers
    register_default_resolvers()
    text=json.loads((DELIVERY/'g05_eval_config_yaml.json').read_text())
    cfg=OmegaConf.create(text)
    cfg.output_dir=str(Path(eval_root)/'runtime_metadata')
    cfg.logger.task='robodojo_arx_x5_joint'
    cfg.model.model_arch.pretrained_model_path=None
    cfg.model.model_arch.hf_processor_path=str(BASE/'hf_processor' if origin=='base' else Path(eval_root)/'hf_processor')
    cfg.model.tokenizer.vq_config.ckpt_dir=str(BASE/'action_tokenizer_hf/model.safetensors' if origin=='base' else Path(eval_root)/'action_tokenizer.pt')
    previous=os.getcwd()
    try:
        os.chdir(SOURCE)
        cfg=OmegaConf.create(OmegaConf.to_container(cfg,resolve=True))
    finally:os.chdir(previous)
    assert (cfg.model.model_arch.action_dim,cfg.model.model_arch.proprio_dim,cfg.data.action_size,cfg.model.model_arch.num_input_images)==(20,20,32,3)
    assert not cfg.model.model_arch.discrete_action and cfg.model.model_arch.continuous_action
    assert cfg.model.model_arch.fm.num_flow_samples==8 and cfg.model.model_arch.ar.ce_weight==0
    return cfg


def load_native(origin,eval_root,device='cpu'):
    Native=native_imports();cfg=target_config(origin,eval_root)
    from g05.utils.checkpoint.checkpoint_utils import _init_empty_weights_safe,load_state_dict_safely,_build_bar_token_row_remap_config
    from g05.tokenizer.models.actioncodec2_v2.wrapper import ActionCodecV2Wrapper
    from safetensors.torch import load_file
    from omegaconf import OmegaConf
    original=ActionCodecV2Wrapper.load_model
    def codec_load(self,path):
        if str(path).endswith('.safetensors'):
            state=load_file(path,device='cpu')
            receiver=self if set(state)==set(self.state_dict()) else self.model
            assert set(state)==set(receiver.state_dict()),'official HF codec must exactly match the native model or wrapper keys'
            result=receiver.load_state_dict(state,strict=True)
            assert not result.missing_keys and not result.unexpected_keys
        else:original(self,path)
    ActionCodecV2Wrapper.load_model=codec_load
    try:
        arch=OmegaConf.to_container(cfg.model.model_arch,resolve=True);arch.pop('_target_',None)
        with _init_empty_weights_safe() as deferred:policy=Native(**arch)
    finally:ActionCodecV2Wrapper.load_model=original
    path=BASE/'checkpoints/model_state_dict.pt' if origin=='base' else Path(eval_root)/'checkpoints/checkpoint'
    checkpoint=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
    state=checkpoint['model_state_dict'];config={}
    remap=_build_bar_token_row_remap_config(policy,state)
    if remap is not None:config['token_row_remap']=remap
    info=load_state_dict_safely(policy,state,extra_prefixes=['normalizer.'],load_config=config,return_info=True)
    assert info['loaded_count']==len(policy.model.state_dict()),(info['loaded_count'],len(policy.model.state_dict()))
    assert not info['unexpected_keys'] and not info['truly_missing'],info
    assert origin!='eval' or not info['mismatched_keys'],'published eval must restore every exact shape'
    for module,sd,strict,kwargs in deferred:
        if any(p.is_meta for p in list(module.parameters())+list(module.buffers())):
            result=module.load_state_dict(sd,strict=strict,assign=True,**kwargs)
            assert not result.missing_keys and not result.unexpected_keys
    assert not any(p.is_meta for p in policy.parameters())
    if cfg.model.model_weights_to_bf16:policy=policy.to(torch.bfloat16)
    policy.apply_fp32_params();policy=policy.to(device).eval()
    # The published tokenizer is a non-Module facade. The official serving
    # entrypoint moves it explicitly after moving the policy.
    policy.action_tokenizer.to(device)
    receipt=dict(source_root=str(SOURCE),source_commit='e08ba78888b233b77ed2bb2d92886a52360a1081',
        checkpoint=str(path),loaded_tensors=info['loaded_count'],partial_loaded_keys=info['partial_loaded_keys'],
        shape_mapping=[dict(name=n,target_shape=list(a),published_shape=list(b)) for n,a,b in info['mismatched_keys']],
        token_row_remap_by_native_token_identity=remap is not None,parameters=sum(p.numel() for p in policy.parameters()),
        target_configuration=OmegaConf.to_container(cfg,resolve=True),
        dtypes={str(d):sum(p.numel() for p in policy.parameters() if p.dtype==d) for d in {p.dtype for p in policy.parameters()}},
        original_optimizer_imported=False)
    del checkpoint,state,deferred
    return policy,cfg,path,receipt


def add_low_rank(policy):
    policy.requires_grad_(False);expert=policy.model.action_expert;installed=[]
    for name,child in list(expert.named_modules()):
        if type(child) is not torch.nn.Linear or name.split('.')[0] in PROJECTIONS:continue
        parent,_,leaf=name.rpartition('.');owner=expert.get_submodule(parent) if parent else expert
        setattr(owner,leaf,LinearLowRank(child,32,16));installed.append(name)
    for name in PROJECTIONS:
        if hasattr(expert,name):getattr(expert,name).requires_grad_(True)
    policy.model.proprio_embedder.requires_grad_(True)
    assert installed
    return dict(rank=32,alpha=16,installed_modules=installed,full_native_projections=list(PROJECTIONS),
        full_native_proprio_embedder=True,initial_low_rank_output='exact zero',
        trainable_parameters=sum(p.numel() for p in policy.parameters() if p.requires_grad))


def make_processor(cfg):
    from g05.utils.data.processor_utils import build_processors
    from g05.data_processor.transforms.action_filter import BaseActionFilter
    raw=json.loads((DELIVERY/'g05_eval_dataset_stats_json.json').read_text())
    def tensors(value):
        if isinstance(value,dict):return {k:tensors(v) for k,v in value.items()}
        if isinstance(value,list):
            try:return torch.tensor(value,dtype=torch.float32)
            except (TypeError,ValueError):return [tensors(v) for v in value]
        return value
    processor=build_processors(cfg);processor.set_normalizer_from_stats(tensors(raw));processor.eval()
    sub=processor['robodojo']
    safe=BaseActionFilter();safe.set_shape_meta(sub.shape_meta);sub.action_filter=safe
    sub.action_horizon=32
    return sub,raw


def raw_window(item):
    state=item['states']['joint'].float();action=item['actions']['joint'][:32].float()
    meta=item['metadata'];names=('left_arm','left_gripper','right_arm','right_gripper')
    intervals=((0,6),(6,7),(7,13),(13,14))
    return dict(state={k:state[a:b].unsqueeze(0) for k,(a,b) in zip(names,intervals)},
        action={k:action[:,a:b] for k,(a,b) in zip(names,intervals)},
        images={target:item['decoded_images'][source].unsqueeze(0) for target,source in
            zip(('cam_high','cam_left_wrist','cam_right_wrist'),('cam_head','cam_left_wrist','cam_right_wrist'))},
        action_is_pad=torch.zeros(32,dtype=torch.bool),state_is_pad=torch.zeros(1,dtype=torch.bool),
        image_is_pad=torch.zeros(1,dtype=torch.bool),task=meta['instruction'],embodiment='robodojo',frequency=25.,idx=0)


def physical_chunk(processor,native,proprio):
    decoded=processor.postprocess(dict(action=native,proprio=proprio))['action']
    return torch.cat([decoded[k] for k in ('left_arm','left_gripper','right_arm','right_gripper')],-1).float()


class Recipe:
    def __init__(self,value):self.value=value
    def to_dict(self):return self.value


class G05Branch:
    def __init__(self,origin,eval_root,microbatch=8,install_adaptation=True,enable_eval_graph=False):
        assert microbatch in (1,2,4,8)
        self.eval_graph_enabled=bool(enable_eval_graph);self.eval_graph=None;self.eval_graph_profile=None
        self.runtime_cache_reservation_bytes=0;self._eval_graph_runtime_recorded=False;self._eval_graph_fallback_recorded=False
        graph_configuration=None
        pass
        from omegaconf import OmegaConf
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.policy,cfg,self.init_path,loading=load_native(origin,eval_root,'cuda:0')
        self.processor,statistics=make_processor(cfg)
        self.origin=origin;self.microbatch=microbatch;self.horizon=32;self.action_width=14;self.action_mode='joint'
        self.origin_asset_id='m11_base'
        self.action_contract_id='arx_x5_joint14_25Hz_physical'
        self.native_action_contract_id='g05_fm_h32_grouped20_q01q99_absolute_robodojo'
        self.native_dimension_mask=[i in PHYSICAL_SLOTS for i in range(20)]
        self.config=Recipe(OmegaConf.to_container(cfg,resolve=True));self.model_settings=self.config.value['model']
        self.adaptation=None;self.optimizer=None;self.scheduler=None;self.trainable={};self.snapshot={}
        if install_adaptation:self.install_adaptation()
        self.initialization={**loading,'adaptation_seed':2026,'microbatch':microbatch,
            'target_statistics':statistics,'action_encoding':'published GroupedPaddingMerger left6,pad3,leftgripper,right6,pad3,rightgripper; absolute joint and gripper;32 complete steps; source25Hz',
            'physical_slots':list(PHYSICAL_SLOTS),'normalization':'same published target stepwise action q01/q99, global state q01/q99; complete native masks and numerical constants',
            'images':'published native CPU uint8 Resize256, ToTensor and Normalize0.5 for all three RGB cameras; native train_head equals native val_exterior numerical image transform',
            'precision':'published model_weights_to_bf16=False; all original floating model weights retain FP32; native CUDA BF16 autocast plus original FP32 parameter rules; adapter/projection mastersFP32',
            'adaptation':self.adaptation,'objective':'complete native FM-only; num_flow_samples8, pi_convention beta time, native padding_action_weight0 and complete masks,ce_weight0',
            'optimizer':'AdamW native lr1e-4,betas0.9/0.95,weight_decay1e-10; original warmup/constant/cosine scheduler over512 updates; clip1;8windows accumulated perupdate',
            'public_eval_step':150000,'original_optimizer_imported':False}
        if graph_configuration:
            self.initialization['evaluation_acceleration']=dict(enabled=True,**graph_configuration,
                graph_cache_max_entries=1,profile_history_max_entries=0,native_batch=1,
                native_horizon=32,native_action_width=20,physical_action_width=14,
                copied_context='current original noise, masks, positions and all sparse KV/conv/recurrent states before every replay',
                scope='evaluation acceleration')

    def install_adaptation(self):
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.adaptation=add_low_rank(self.policy)
        self.trainable={n:p for n,p in self.policy.named_parameters() if p.requires_grad}
        for p in self.trainable.values():p.data=p.data.float()
        self.snapshot={n:p.detach().to('cpu',copy=True).pin_memory() for n,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.reset()
        if hasattr(self,'initialization'):self.initialization['adaptation']=self.adaptation

    def reset(self):
        if self.optimizer is not None:self.optimizer.zero_grad(set_to_none=True)
        self.optimizer=None;self.scheduler=None
        with torch.no_grad():
            for name,p in self.trainable.items():p.copy_(self.snapshot[name],non_blocking=True);p.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.create_optimizer()

    def create_optimizer(self):
        from g05.utils.training.get_scheduler import get_scheduler
        cfg=self.model_settings
        self.optimizer=torch.optim.AdamW(self.policy.get_optim_param_groups(cfg['learning_rate'],cfg['weight_decay'],backbone_lr_multiplier=cfg.get('backbone_lr_multiplier',1.)),
            lr=cfg['learning_rate'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
        self.scheduler=get_scheduler(cfg['lr_scheduler_type'],self.optimizer,num_warmup_steps=int(512*cfg['warmup_ratio']),num_training_steps=512,
            lr_min_ratio=cfg['lr_min_ratio'],constant_end_ratio=cfg['constant_end_ratio'])

    def batch(self,items,training=False):
        self.processor.train() if training else self.processor.eval()
        return [self.processor.preprocess(raw_window(item)) for item in items]

    def collate(self,items):
        from g05.models.g05.inferencer import PolicyInferencer
        from g05.utils.common.pytorch_utils import dict_apply
        batch=PolicyInferencer._collate(items,0)
        return dict_apply(batch,lambda value:value.to('cuda:0',non_blocking=True) if isinstance(value,torch.Tensor) else value)

    @torch.inference_mode()
    def predict(self,batch,seeds):
        self.policy.eval();output=[];raw=[]
        pass
        for sample,seed in zip(batch,seeds):
            torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
            one=self.collate([sample]);one.pop('action',None);one.pop('action_is_pad',None);one.pop('gt_action',None)
            scope=self.eval_graph.installed() if self.eval_graph_enabled else contextlib.nullcontext()
            with torch.autocast('cuda',dtype=torch.bfloat16),scope:result=self.policy.predict_action(one,action_source='fm')
            pass
            native=result['action'].float();raw.append(native)
            physical=physical_chunk(self.processor,native.cpu(),one['proprio'].cpu())
            output.append(physical.to('cuda:0'))
        self.last_native_chunk=torch.cat(raw,0).float()
        return torch.cat(output,0).float()


    def close(self):
        if self.eval_graph is not None:self.eval_graph.close()
