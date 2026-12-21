#!/usr/bin/env python3
"""Strict native A1.5 actor and frozen WAN loading without duplicate VLM assets."""
from pathlib import Path
import importlib.util
import sys
import types
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from .common import ROOT, DATA, json
import torch

OLD=DATA/'foundation'
SOURCE=ROOT/'sources/XPolicyLab/policy/InternVLA_A1_5/internvla_a1_5'
BASE=OLD/'assets/weights/m10'
TEACHER=OLD/'assets/weights/m202'
PROCESSOR=OLD/'assets/components/qwen35_2b_processor'


def imports():
    sys.path[:0]=[str(OLD/'runtime/fla_core_05'),str(OLD/'runtime/intern15_deps'),
        str(DATA/'envs/xvla_py312_overlay_55'),str(OLD/'runtime/intern_a1_deps'),str(SOURCE/'src')]
    name='transformers.models.qwen3_5.modeling_qwen3_5'
    import transformers.models.qwen3_5 as package
    path=SOURCE/'src/lerobot/policies/internvla_a1_5/transformers_replace/models/qwen3_5/modeling_qwen3_5.py'
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    for key,value in vars(module).items():
        if key.startswith('Qwen3_5'):setattr(package,key,value)
    package.modeling_qwen3_5=module
    if 'lerobot.policies' not in sys.modules:
        policies=types.ModuleType('lerobot.policies');policies.__path__=[str(SOURCE/'src/lerobot/policies')]
        sys.modules['lerobot.policies']=policies
    from lerobot.policies.internvla_a1_5 import modeling_internvla_a1_5 as native
    from lerobot.policies.internvla_a1_5.configuration_internvla_a1_5 import InternVLAA15Config
    from lerobot.policies.internvla_a1_5.wan.modules import attention as wan_attention
    from lerobot.policies.internvla_a1_5.wan.modules import model as wan_model
    if not (wan_attention.FLASH_ATTN_2_AVAILABLE or wan_attention.FLASH_ATTN_3_AVAILABLE):
        def native_dense_attention(q,k,v,q_lens=None,k_lens=None,**kwargs):
            # A1.5 video sequences are full, equally sized; use WAN SDPA fallback and reject padded/local/scaled variants.
            if q_lens is not None:assert bool((q_lens==q.shape[1]).all())
            if k_lens is not None:assert bool((k_lens==k.shape[1]).all())
            assert kwargs.get('window_size',(-1,-1))==(-1,-1)
            assert kwargs.get('softmax_scale') is None and kwargs.get('q_scale') is None
            if 'version' in kwargs:kwargs['fa_version']=kwargs.pop('version')
            return wan_attention.attention(q,k,v,q_lens=None,k_lens=None,**kwargs)
        wan_model.flash_attention=native_dense_attention
    return native,InternVLAA15Config


def load_native(origin,eval_root,device='cpu'):
    ACTOR=BASE if origin=='base' else Path(eval_root)
    
    native,Config=imports()
    import draccus
    from transformers import Qwen3_5Config,Qwen3_5Tokenizer
    from transformers.initialization import no_init_weights
    from safetensors import safe_open
    from safetensors.torch import load_file
    from lerobot.policies.internvla_a1_5.action_tokens import ensure_qwen35_action_tokens
    exported=json.loads((Path(eval_root)/'config.json').read_text());exported.pop('type',None)
    cfg=draccus.decode(Config,exported)
    cfg.device='cpu';cfg.freeze_vision_encoder=True;cfg.train_expert_only=True
    cfg.gradient_checkpointing=True;cfg.compile_model=False
    cfg.wan_checkpoint_path=str(TEACHER);cfg.wan_config_path=str(TEACHER);cfg.vae_path=str(TEACHER/'Wan2.2_VAE.pth')
    cfg.vlm_model_name_or_path=str(PROCESSOR)
    config=Qwen3_5Config.from_pretrained(PROCESSOR,local_files_only=True)
    with safe_open(ACTOR/'model.safetensors',framework='pt',device='cpu') as handle:
        vocab=handle.get_slice('model.qwen3_5_with_expert.qwen3_5.lm_head.weight').get_shape()[0]
    config.text_config.vocab_size=vocab;config.vocab_size=vocab
    tokenizer=Qwen3_5Tokenizer.from_pretrained(PROCESSOR,local_files_only=True)
    ensure_qwen35_action_tokens(tokenizer)
    qwen=native.Qwen3_5ForConditionalGeneration
    original_qwen=qwen.from_pretrained;original_tokenizer=native.Qwen3_5Tokenizer.from_pretrained
    original_teacher=native.WanVideoModel.from_pretrained
    teacher_receipt={}
    def embedded_qwen(*args,**kwargs):return qwen(config)
    def embedded_tokenizer(*args,**kwargs):return tokenizer
    def strict_teacher(*args,**kwargs):
        # Require complete DiT shards instead of the upstream random fallback.
        model_config={k:v for k,v in json.loads((TEACHER/'config.json').read_text()).items() if not k.startswith('_')}
        teacher=native.WanVideoModel(model_config=model_config,vae_path=str(TEACHER/'Wan2.2_VAE.pth'),device='cpu',precision=cfg.video_precision)
        expected=set(teacher.wan_model.state_dict());loaded=set()
        for path in sorted(TEACHER.glob('diffusion_pytorch_model-*-of-*.safetensors')):
            values=load_file(path,device='cpu')
            values={k.removeprefix('dit.'):v for k,v in values.items()}
            assert not loaded&set(values) and set(values)<=expected
            result=teacher.wan_model.load_state_dict(values,strict=False)
            assert not result.unexpected_keys;loaded.update(values)
        assert loaded==expected,sorted(expected-loaded)
        teacher_receipt.update({'DiT_tensors':len(loaded),'native_VAE_strict_load':True,
            'teacher_parameters':sum(p.numel() for p in teacher.parameters()),'random_fallback_allowed':False})
        return teacher
    try:
        qwen.from_pretrained=staticmethod(embedded_qwen)
        native.Qwen3_5Tokenizer.from_pretrained=staticmethod(embedded_tokenizer)
        native.WanVideoModel.from_pretrained=staticmethod(strict_teacher)
        torch.manual_seed(2026)
        with no_init_weights():policy=native.InternVLAA15Policy(cfg)
    finally:
        qwen.from_pretrained=original_qwen
        native.Qwen3_5Tokenizer.from_pretrained=original_tokenizer
        native.WanVideoModel.from_pretrained=original_teacher
    # The actor intentionally excludes the independent frozen WAN weights.
    state=load_file(ACTOR/'model.safetensors',device='cpu')
    head='model.qwen3_5_with_expert.qwen3_5.lm_head.weight'
    embedding='model.qwen3_5_with_expert.qwen3_5.model.language_model.embed_tokens.weight'
    policy.model.qwen3_5_with_expert.qwen3_5.tie_weights()
    assert policy.model.qwen3_5_with_expert.qwen3_5.get_input_embeddings().weight is policy.model.qwen3_5_with_expert.qwen3_5.lm_head.weight
    state[embedding]=state[head]
    outcome=policy.load_state_dict(state,strict=False)
    assert not outcome.unexpected_keys,outcome.unexpected_keys
    assert all(k.startswith('model.wan_video_model.') for k in outcome.missing_keys),outcome.missing_keys
    assert set(outcome.missing_keys)=={'model.wan_video_model.'+k for k in policy.model.wan_video_model.state_dict()}
    del state
    policy.model.set_requires_grad();policy.model._setup_wan_grad()
    cfg.device=device;policy.to(device)
    # Native Wan2_2_VAE is a plain holder, so Module.to()/parameters() do not
    # include its model or normalization tensors. Move and count it explicitly.
    vae=policy.model.wan_video_model.vae
    vae.device=device;vae.model.to(device);vae.scale=[v.to(device) for v in vae.scale]
    original_encode=policy.model.wan_video_model.encode_video
    def encode_video(self,images):
        # DiT uses BF16; the native independent VAE keeps FP32 parameters.
        # Match its input dtype explicitly without recasting VAE weights.
        return original_encode(images.to(dtype=self.vae.dtype))
    policy.model.wan_video_model.encode_video=types.MethodType(encode_video,policy.model.wan_video_model)
    vae_parameters=sum(p.numel() for p in vae.model.parameters())
    teacher_receipt['VAE_parameters_outside_Module_registry']=vae_parameters
    teacher_receipt['VAE_input_and_parameter_dtype']='native float32; DiT remains bfloat16'
    receipt={'source_commit':'e08ba78888b233b77ed2bb2d92886a52360a1081',
        'actor_parameters':sum(p.numel() for n,p in policy.named_parameters() if not n.startswith('model.wan_video_model.')),
        'registered_parameters':sum(p.numel() for p in policy.parameters()),
        'total_resident_parameters':sum(p.numel() for p in policy.parameters())+vae_parameters,
        'trainable_parameters':sum(p.numel() for p in policy.parameters() if p.requires_grad),
        'trainable_bytes':sum(p.numel()*p.element_size() for p in policy.parameters() if p.requires_grad),
        'actor_missing_only_external_teacher':True,'teacher':teacher_receipt,
        'native_low_cost_path':'train_expert_only=true, frozen vision/VLM/WAN, native learnable tokens/action expert/projections, gradient_checkpointing',
        'objective':'native10*continuous_action_flow + video_flow_prediction(weight1); enable_vqa_loss=true with native label_mode NONE for RoboDojo continuous demonstrations',
        'state_tokenization':True,'native_video_frame_offsets':[0,12,25,37,50],
        'teacher_asset_root':str(TEACHER),'actor_asset_root':str(ACTOR),
        'native_actor_config':exported,'actual_policy_config':vars(cfg),
        'teacher_precision':cfg.video_precision,'teacher_random_fallback_disabled':True}
    receipt['WAN_attention_backend']='official WAN attention() CUDA SDPA fallback; full-length assertions, no padding/local window/scaling'
    qwen_module=sys.modules['transformers.models.qwen3_5.modeling_qwen3_5']
    receipt['Qwen_kernel_availability_at_runtime']={name:{
        'available':getattr(qwen_module,name) is not None,
        'implementation_module':getattr(getattr(qwen_module,name),'__module__',None)}
        for name in ['causal_conv1d_fn','causal_conv1d_update','chunk_gated_delta_rule','fused_recurrent_gated_delta_rule']}
    receipt['availability_scope']='runtime kernel availability on the current device'
    return policy,tokenizer,cfg,receipt
