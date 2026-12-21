"""RoboDojo G0Plus3B paired origins with the published target processor."""
from __future__ import annotations

import copy
import json
import os
import sys
import types
from pathlib import Path

import torch

from .common import DATA, DELIVERY, ROOT, pq

SOURCE=ROOT/'sources/XPolicyLab/policy/GalaxeaVLA/GalaxeaVLA'
BASE=DATA/'foundation/assets/weights/m09/G0Plus_3B_base/checkpoints/model_state_dict.pt'
TOKENIZER=DATA/'tokenizers/paligemma_tokenizer.model'


def published_document(name):
    return json.loads((DELIVERY/f'g0_eval_{name}.json').read_text())


def native_imports():
    sys.path.insert(0,str(SOURCE/'src'))
    from accelerate import PartialState
    PartialState(cpu=True)
    from galaxea_fm.models.galaxea_zero.galaxea_zero_policy import GalaxeaZeroPolicy
    return GalaxeaZeroPolicy


def load_native(origin,eval_root,device='cpu',dtype=None):
    from accelerate import init_empty_weights
    NativePolicy=native_imports()
    config=copy.deepcopy(published_document('config_yaml'))
    arch=config['model']['model_arch']
    arch.pop('_target_',None)
    arch['pretrained_model_path']=None
    arch['vla_training_strategy']='action-expert-only'
    assert (arch['action_dim'],arch['proprio_dim'],arch['horizon_steps'],arch['num_input_images'])==(14,14,32,3)
    with init_empty_weights(include_buffers=False):policy=NativePolicy(**arch)
    path=BASE if origin=='base' else Path(eval_root)/'model.pt'
    state=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    if 'model_state_dict' in state:state=state['model_state_dict']
    missing,unexpected=policy.load_state_dict(state,strict=True,assign=True)
    assert not missing and not unexpected
    assert policy.model.joint_model.mixtures['action'] is policy.model.joint_model.mixtures['proprio']
    assert not any(p.is_meta for p in policy.parameters())
    receipt={'source_commit':'e08ba78888b233b77ed2bb2d92886a52360a1081','source_root':str(SOURCE),
        'variant':'G0Plus_3B_base; published eval path retains G0Puls spelling',
        'origin_checkpoint':str(path),'strict_loaded_tensors':len(state),'shape_mismatches':[],
        'parameters':sum(p.numel() for p in policy.parameters()),
        'trainable_parameters':sum(p.numel() for p in policy.parameters() if p.requires_grad),
        'target_configuration':config,'native_action_proprio_tied':True}
    del state
    policy.to(device=device,dtype=dtype)
    return policy,config,path,receipt


def low_instruction(self,data):
    text=data['task']
    if '@' in text:text=text.split('@')[0 if self.use_zh_instruction else 1]
    return f'[Low]: {text}'


def make_processor(device='cpu'):
    native_imports()
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from transformers import GemmaTokenizer
    from galaxea_fm.models.galaxea_zero.paligemma.tokenizer import PaliGemmaTokenizer
    doc=published_document('config_yaml')
    settings=copy.deepcopy(doc['data']['processor'])
    assert settings['drop_high_level_prob']==1. and not settings['use_zh_instruction']
    token_settings=settings.pop('tokenizer');token_settings.pop('_target_',None)
    token_settings.pop('tokenizer_params')
    tokenizer=PaliGemmaTokenizer.__new__(PaliGemmaTokenizer)
    tokenizer.tokenizer=GemmaTokenizer(vocab_file=str(TOKENIZER),add_bos_token=False,add_eos_token=False)
    for name,value in token_settings.items():setattr(tokenizer,name,value)
    tokenizer.tokenizer.pad_token_id=tokenizer.pad_token_id
    tokenizer.total_image_tokens=tokenizer.num_input_images*tokenizer.num_tokens_per_image
    tokenizer.max_image_text_tokens=tokenizer.total_image_tokens+tokenizer.max_text_tokens
    processor=instantiate(OmegaConf.create(settings),tokenizer=None)
    processor.tokenizer=tokenizer
    # Published probability is exactly one, so its branch is deterministic.
    processor.augment_instruction=types.MethodType(low_instruction,processor)
    raw_stats=published_document('dataset_stats_json')
    stats={kind:{name:{key:torch.tensor(value,dtype=torch.float32,device=device)
        for key,value in entries.items()} for name,entries in group.items()} for kind,group in raw_stats.items()}
    processor.set_normalizer_from_stats(stats)
    processor.eval()
    return processor,raw_stats


class Recipe:
    def __init__(self,configuration):self.configuration=configuration
    def to_dict(self):return self.configuration


class G0Branch:
    def __init__(self,origin,eval_root,microbatch=8,keep_native_precision=False,enable_eval_graph=False):
        assert microbatch in (1,2,4,8)
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.policy,configuration,self.init_path,loading=load_native(origin,eval_root,'cuda:0',torch.bfloat16)
        self.processor,stats=make_processor('cuda:0')
        self.origin=origin;self.microbatch=microbatch;self.horizon=32;self.action_width=14;self.action_mode='joint'
        self.eval_graph_enabled=bool(enable_eval_graph);self.eval_graph=None;self.eval_graph_profile=None
        self.runtime_cache_reservation_bytes=(128<<20) if self.eval_graph_enabled else 0
        self._eval_graph_runtime_recorded=False
        self._eval_graph_fallback_recorded=False
        self.action_contract_id='arx_x5_joint14_25Hz_physical'
        self.trainable={name:p for name,p in self.policy.named_parameters() if p.requires_grad}
        assert self.trainable and not any('vision_tower.' in n or '.mixtures.vlm.' in n or 'embed_tokens.' in n for n in self.trainable)
        if not keep_native_precision:
            for p in self.trainable.values():p.data=p.data.float()
        self.snapshot={name:p.detach().to('cpu',copy=True).pin_memory() for name,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.model_settings=configuration['model'];self.config=Recipe(configuration)
        self.initialization={**loading,'target_statistics':stats,'adaptation_seed':2026,'microbatch':microbatch,
            'normalization':'same published RoboDojo stepwise z-score actions; absolute grippers constant0/1; global state z-score; native std_reg1e-8',
            'action_encoding':'native RelativeJointTransform on both6-joint arms to current state; grippers absolute; native ConcatLeftAlign14',
            'images':'three real RGB cameras head,leftwrist,rightwrist; official CPU uint8 torchvision.Resize224 then ToTensor and Normalize0.5, followed by native batch CUDA transfer',
            'instruction':'published deterministic drop_high_level_prob1: [Low]: text; native PaliGemma Task template,55 text+768 image tokens',
            'tokenizer_source':str(TOKENIZER),'tokenizer_type':'native PaliGemmaTokenizer with local original Gemma sentencepiece vocabulary',
            'precision':'official BF16 deployment initialization; trainable masters FP32 preserving those exact rounded initial values; frozen backbone BF16 and native CUDA BF16 autocast; native physical processor FP32',
            'adaptation':'native action-expert-only; joint proprio/action expert sharing retained; full original encoders/decoder; native flow objective',
            'optimizer':'native AdamW2.5e-5,betas0.9/0.95,wd0.01; native cosine scheduler warmup1000 over512; clip1; cumulative8windows/update',
            'native_prediction_steps':int(self.policy.model.num_inference_steps),'physical_source_frequency':25}
        pass
        self.reset()

    def promote_trainable_master_state(self):
        """Promote trainable parameters to FP32 master copies."""
        for p in self.trainable.values():p.data=p.data.float()
        self.snapshot={name:p.detach().to('cpu',copy=True).pin_memory() for name,p in self.trainable.items()}
        self.reset()

    def reset(self):
        self.optimizer=None
        with torch.no_grad():
            for name,p in self.trainable.items():p.copy_(self.snapshot[name],non_blocking=True);p.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        cfg=self.model_settings
        self.optimizer=torch.optim.AdamW(self.policy.get_optim_param_groups(cfg['learning_rate'],cfg['weight_decay']),
            lr=cfg['learning_rate'],betas=tuple(cfg['betas']),weight_decay=cfg['weight_decay'])
        from galaxea_fm.utils.get_scheduler import get_scheduler
        self.scheduler=get_scheduler(cfg['lr_scheduler_type'],self.optimizer,num_warmup_steps=cfg['warmup_steps'],num_training_steps=512)
        assert not self.optimizer.state

    def batch(self,samples,training):
        self.processor.train() if training else self.processor.eval()
        processed=[];device=self.policy.device
        for item in samples:
            state=item['states']['joint'].to(device)
            data={'task':item['metadata']['instruction'],'state':{},'images':{},'idx':torch.tensor(0,device=device),
                'state_is_pad':torch.zeros(1,device=device,dtype=torch.bool),'image_is_pad':torch.zeros(1,device=device,dtype=torch.bool)}
            for meta in self.processor.shape_meta['state']:
                start,end=meta['slice'];data['state'][meta['key']]=state[start:end][None]
            for key,camera in (('cam_high','cam_head'),('cam_left_wrist','cam_left_wrist'),('cam_right_wrist','cam_right_wrist')):
                # Keep the published uint8 Resize rounding before CUDA transfer.
                data['images'][key]=item['decoded_images'][camera][None]
            if training:
                action=item['actions']['joint'][:32].to(device);data['action']={}
                for meta in self.processor.shape_meta['action']:
                    start,end=meta['slice'];data['action'][meta['key']]=action[:,start:end]
                data['action_is_pad']=torch.zeros(32,device=device,dtype=torch.bool)
            processed.append(self.processor.preprocess(data))
        keys=('input_ids','attention_mask','pixel_values','proprio')+(('action','action_is_pad') if training else ())
        return {key:torch.stack([item[key] for item in processed]).to(device) for key in keys}

    def physical(self,native,proprio):
        result=self.processor.postprocess({'action':native.float(),'proprio':proprio.float()})
        return torch.cat([result['action'][meta['key']] for meta in self.processor.shape_meta['action']],-1).float()

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.policy.eval();self.processor.eval();output=[]
        if seeds is None:seeds=[seed+i for i in range(batch['proprio'].shape[0])]
        for index,seed in enumerate(seeds):
            torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
            one={key:value[index:index+1] for key,value in batch.items()}
            with torch.autocast('cuda',dtype=torch.bfloat16):native=self.policy.forward_inference(**one)
            output.append(self.physical(native,one['proprio']))
        return torch.cat(output,0).float()

    def close(self):
        if self.eval_graph is not None:self.eval_graph.close()
