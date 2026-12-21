"""Twin-specific InternVLA actor profile from author evaluation metadata."""
import json
from pathlib import Path
import types
import torch
from . import TMP_ROOT

META=TMP_ROOT/'twin_sources/target_configs/m10'

def load_a15():
    from native_backends.v6_12 import intern_a15_loader as source
    native,Config=source.imports()
    import draccus
    from transformers import Qwen3_5Config,Qwen3_5Tokenizer
    from transformers.initialization import no_init_weights
    from safetensors import safe_open
    from safetensors.torch import load_file
    from lerobot.policies.internvla_a1_5.action_tokens import ensure_qwen35_action_tokens
    exported=json.loads((META/'config.json').read_text());exported.pop('type',None)
    config=draccus.decode(Config,exported)
    # Exactly the official evaluation/RoboTwin/inference.py load_policy switch.
    config.action_loss_only=True;config.inference_backend='standard';config.device='cpu'
    config.vlm_model_name_or_path=str(source.PROCESSOR);config.compile_model=False
    qwen_config=Qwen3_5Config.from_pretrained(source.PROCESSOR,local_files_only=True)
    with safe_open(source.BASE/'model.safetensors',framework='pt',device='cpu') as f:
        vocab=f.get_slice('model.qwen3_5_with_expert.qwen3_5.lm_head.weight').get_shape()[0]
    qwen_config.text_config.vocab_size=vocab;qwen_config.vocab_size=vocab
    tokenizer=Qwen3_5Tokenizer.from_pretrained(source.PROCESSOR,local_files_only=True)
    ensure_qwen35_action_tokens(tokenizer)
    cls=native.Qwen3_5ForConditionalGeneration;original=cls.from_pretrained
    old_tokenizer=native.Qwen3_5Tokenizer.from_pretrained
    cls.from_pretrained=staticmethod(lambda *a,**kw:cls(qwen_config))
    native.Qwen3_5Tokenizer.from_pretrained=staticmethod(lambda *a,**kw:tokenizer)
    try:
        with no_init_weights():policy=native.InternVLAA15Policy(config)
    finally:cls.from_pretrained=original;native.Qwen3_5Tokenizer.from_pretrained=old_tokenizer
    state=load_file(source.BASE/'model.safetensors',device='cpu')
    policy.model.qwen3_5_with_expert.qwen3_5.tie_weights()
    head='model.qwen3_5_with_expert.qwen3_5.lm_head.weight'
    embedding='model.qwen3_5_with_expert.qwen3_5.model.language_model.embed_tokens.weight'
    state[embedding]=state[head]
    # Official action_loss_only deployment omits only the training video branch.
    unused={k:list(v.shape) for k,v in state.items() if k.startswith(('model.wan_video_model.','model.learnable_to_wan_proj.')) or k=='model._wan_grid_sizes'}
    weights={k:v for k,v in state.items() if k not in unused}
    result=policy.load_state_dict(weights,strict=True)
    proof=dict(base_checkpoint=str(source.BASE/'model.safetensors'),checkpoint_keys=len(state),restored_keys=len(weights),
        native_training_only_keys_omitted=unused,missing=list(result.missing_keys),unexpected=list(result.unexpected_keys))
    del state,weights
    policy.to(device='cuda',dtype=torch.float32).eval().requires_grad_(False);config.device='cuda'
    return policy,config,source,proof

class Native:
    def __init__(self,mid=10,bench='robotwin',board=None):
        if mid!=10 or bench!='robotwin' or board is not None:raise ValueError('Twin A1.5 native actor profile only')
        from . import activate
        core,_=activate();torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.policy,config,source,loading=load_a15()
        from native_backends.v6_12.intern_a15 import InternA15Branch,encode_state
        from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import InternVLAA15ChatProcessorTransformFn
        from native_backends.v6_12.generation_target.native_capture import InternFlowGenerationCapture
        adapter=InternA15Branch.__new__(InternA15Branch)
        adapter.policy=self.policy;adapter.config=config;adapter.init_path=source.BASE
        adapter.horizon=50;adapter.action_mode='joint';adapter.action_width=14
        raw=json.loads((META/'stats.json').read_text())['aloha']
        adapter.stats={k:{n:torch.tensor(v,device='cuda',dtype=torch.float32) for n,v in raw[k].items() if n in ('mean','std')} for k in ('observation.state','action')}
        adapter.native_indices=torch.tensor([0,1,2,3,4,5,7,8,9,10,11,12,13,15],device='cuda')
        adapter.delta_mask=torch.zeros(14,device='cuda')
        chat=InternVLAA15ChatProcessorTransformFn(pretrained_model_name_or_path=str(source.PROCESSOR),
            tokenize_state=True,max_state_dim=32,max_length=650,mode='eval',action_mode='joint')
        chat._encode_state=types.MethodType(encode_state,chat);adapter.chats={'eval':chat}
        adapter.initialization=dict(backend='native author standard FP32 actor inference',normalization='Twin aloha fixed mean/std+1e-6; absolute joint action; physical14 normalized before32 sparse reorder and state text tokenization')
        self.adapter=adapter;self.model=self.policy;self.mid=mid;self.bench=self.benchmark=bench
        self.hidden=InternFlowGenerationCapture(adapter,mid)
        self.checkpoint=str(source.BASE/'model.safetensors');self.init_scope='action_pretrained_base; complete A1.5 base actor; official inference action_loss_only video teacher omission; Twin target checkpoint bytes0'
        self.contract=self.hidden.generation_contract()
        self.contract.update(benchmark=bench,base_stage='action_pretrained_base',normalization=adapter.initialization['normalization'],
            state_action_stats_source=str(META/'stats.json'),stats_key='aloha',action_encoding='absolute joint14; no state delta addition',
            native_precision='official RoboTwin inference default FP32 full actor, inputs FP32; no external autocast',
            native_evaluation_revision='e6fc904f9edbfb14532e97095fc2372202517f76',
            target_sidecar_revision='af0d0e26033f9279bbb07fe6c490bf00ca137890',
            weight_revision='325331b52fc788a7a84419dfcb4930a43b14df1e',
            requires_history=False,images='three current real RGB views, native resize_with_pad224',
            teacher_scope='action_loss_only=True; video teacher and projector omitted, foresight tokens retained',
            target_weights_loaded=False)
        self._prepared={}
        
    def batch(self,item):
        key=item['metadata']['observation_id']
        if key not in self._prepared:self._prepared={key:self.adapter._one(item,False)[0]}
        # Published to_policy_batch uses the selected FP32 deployment dtype.
        return {k:(v.float() if isinstance(v,torch.Tensor) and v.is_floating_point() else v) for k,v in self._prepared[key].items()}
    def run(self,item,seed,capture=True):
        batch=self.batch(item);torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed));self.last_native_output=None
        with torch.no_grad():
            if capture:
                with self.hidden.capture():result=self.policy.predict_action_chunk(batch)
            else:result=self.policy.predict_action_chunk(batch)
        self.last_native_output=result.detach().clone()
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)

class A1Native(Native):
    """A1's separate original evaluation contract: delta joints, FP32, T=2."""
    def __init__(self,mid=8,bench='robotwin',board=None):
        if mid!=8 or bench!='robotwin' or board is not None:raise ValueError('Twin A1 profile only')
        from . import activate
        core,_=activate()
        from native_backends.v6_12.intern_a1 import load_policy,InternA1Branch
        from native_backends.v6_12.generation_target.native_capture import InternFlowGenerationCapture
        meta=TMP_ROOT/'twin_sources/target_configs/m08'
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.policy,config,processor,path=load_policy('base',meta)
        self.policy.to(dtype=torch.float32).eval().requires_grad_(False)
        adapter=InternA1Branch.__new__(InternA1Branch)
        adapter.policy=self.policy;adapter.config=config;adapter.processor=processor;adapter.init_path=path
        adapter.horizon=50;adapter.action_width=14;adapter.action_mode='joint'
        raw=json.loads((meta/'stats.json').read_text())['aloha']
        adapter.stats={k:{n:torch.tensor(v,device='cuda',dtype=torch.float32) for n,v in raw[k].items() if n in ('mean','std')} for k in ('observation.state','action')}
        adapter.delta_mask=torch.ones(14,device='cuda');adapter.delta_mask[[6,13]]=0
        adapter.initialization=dict(backend='native original A1 Twin FP32 inference',normalization='published Twin aloha mean/std+1e-6, first14 native32 slots; delta12 joints and absolute2 grippers')
        self.adapter=adapter;self.model=self.policy;self.mid=mid;self.bench=self.benchmark=bench
        self.hidden=InternFlowGenerationCapture(adapter,mid)
        self.checkpoint=str(path/'model.safetensors');self.init_path=path
        self.init_scope='action_pretrained_base; complete original A1 base action+understanding+Cosmos parameters strictly restored; no target checkpoint parameters'
        self.contract=self.hidden.generation_contract()
        self.contract.update(benchmark=bench,base_stage='action_pretrained_base',normalization=adapter.initialization['normalization'],
            state_action_stats_source=str(meta/'stats.json'),stats_key='aloha',
            action_encoding='native default delta joint12 to observed state, absolute grippers6/13; first14 native32 slots',
            native_precision='Twin FP32 policy and inputs',
            native_evaluation_revision='6c22d0d10232c3f60d05ede092a0c4400f1b64a1',
            target_sidecar_revision='ecfef92db626844aca31f25aab5fbf12a4a40f45',
            weight_revision='08cf716d413aa8208a34f346cd8824e6ff901205',requires_history=False,
            images='three real cameras, native source f-15/current two frames, pad224; no decoded future frame',
            target_weights_loaded=False)
        self._prepared={}
        
    def batch(self,item):
        key=item['metadata']['observation_id']
        if key not in self._prepared:
            batch=self.adapter._one(item,False)[0]
            for i in range(3):batch[f'observation.images.image{i}']=batch[f'observation.images.image{i}'][:,:2]
            self._prepared={key:batch}
        return self._prepared[key]
    def run(self,item,seed,capture=True):
        batch=self.batch(item);torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed));self.last_native_output=None
        with torch.no_grad():
            if capture:
                with self.hidden.capture():result,_=self.policy.predict_action_chunk(batch,decode_image=False)
            else:result,_=self.policy.predict_action_chunk(batch,decode_image=False)
        self.last_native_output=result.detach().clone()
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)
