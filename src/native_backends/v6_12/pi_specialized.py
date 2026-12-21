"""Native SF spatial objective and complete origin resets for RoboDojo."""
from __future__ import annotations
from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
import concurrent.futures
import dataclasses
import gc
import json
import math
import os
import sys
import time
import types
from pathlib import Path
import torch
import torch.nn.functional as F
from .common import DATA,DELIVERY,RAM,ROOT,GIB,pq
from .pi import PiConfig,published_statistics,resize_native_pil,TOKENIZER,BASE_ROOTS

SF_SOURCE=ROOT/'sources/XPolicyLab/policy/Spatial_Forcing/open_sf'
KINRT_SOURCE=ROOT/'sources/KinRT__590d52802cde804cdc2d0ccb672c1a3a90d76f91/policy/pi05'
VGGT_WEIGHTS=DATA/'foundation/assets/weights/m201/model.safetensors'
CUDA_OVERLAY=Path(str(_assets/'casa/runtime_overlay'))


def resize_with_mask(image):
    resized=resize_native_pil(image)
    height,width=image.shape[-2:];ratio=max(width/224,height/224)
    nh,nw=int(height/ratio),int(width/ratio)
    mask=torch.zeros((224,224),dtype=torch.bool)
    top,left=(224-nh)//2,(224-nw)//2
    mask[top:top+nh,left:left+nw]=True
    return resized,mask


class SpecializedPiBranch:
    native_fewshot_ready=True
    def __init__(self,origin,eval_root,model_id=14,microbatch=1,keep_baseline=False):
        assert model_id==14 and microbatch in (1,2,4,8)
        os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
        os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR','platform')
        os.environ['JAX_PLATFORMS']='cuda'
        sys.path.insert(0,str(CUDA_OVERLAY))
        root=Path(eval_root) if origin=='eval' else BASE_ROOTS[1]
        row=dict(model_root=str(root),params_root=str(root/'params'),format='openpi_orbax',availability='completed',
            source_root=str(SF_SOURCE),tokenizer_file=str(TOKENIZER),pi05=True,action_horizon=50,
            action_dim=32,max_token_len=200,model_id=model_id,origin=origin)
        registry=RAM/'workers'/f'specialized_pi_registry_{os.getpid()}.json'
        registry.parent.mkdir(parents=True,exist_ok=True)
        registry.write_text(json.dumps({'models':{'sf':row}}))
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        from native_backends.pi_runtime import load_pi
        self.runtime=load_pi('sf',device='cuda:0',registry=registry,backend='specialized_native_openpi')
        import jax
        leaves,self.tree=jax.tree.flatten(self.runtime.selected)
        names=['.'.join(map(str,p)) for p in self.runtime.selected.flat_state()]
        self.trainable={name:torch.nn.Parameter(torch.from_dlpack(value).clone()) for name,value in zip(names,leaves)}
        self.runtime.selected=None
        self.origin=origin;self.model_id=model_id;self.microbatch=microbatch;self.config=PiConfig()
        self.origin_asset_id='m14_base' if origin=='base' else pq.read_table(DELIVERY/'manifest.parquet/eval_allowlist_m14.parquet').to_pylist()[0]['origin_asset_id']
        self.init_path=root;self.horizon=50;self.action_width=14;self.action_mode='joint'
        self.action_contract_id='arx_x5_joint14_25Hz_physical'
        raw_stats,stats_payload=published_statistics(model_id)
        self.stats={key:{field:torch.tensor(value,device='cuda:0',dtype=torch.float32)
            for field,value in fields.items()} for key,fields in raw_stats.items()}
        self.joint_delta_mask=torch.zeros(14,dtype=torch.bool,device='cuda:0')
        self.snapshot={n:p.detach().cpu().pin_memory() for n,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.image_pool=concurrent.futures.ThreadPoolExecutor(max_workers=4)
        self.teacher_features={};self.feature_mappings={};self.feature_paths={}
        self.teacher_seconds=0.;self.last_native_loss_components={}
        teacher_asset=None
        self.initialization=dict(mapping=self.runtime.mapping_receipt,statistics=raw_stats,statistics_source=stats_payload,
            native_recipe_source=str(SF_SOURCE/'src/openpi/external_config/pi05sf_jax_robodojo_v21_offcache.py'),
            native_fewshot_ready=True,origin_asset_id=self.origin_asset_id,microbatch=microbatch,
            precision='native BF16 source backbone; FP32 zero-output native LoRA and spatial projector; FP32 physical predictions',
            preprocessing='3 actual RGB cameras; native PIL224 with black letterbox and padding mask; normalized14D tokenize before pad32; published fixed quantiles',
            action_encoding='absolute joint14; adapt_to_pi=False; use_delta_joint_actions=False',
            training='native compute_align_losses(train=True), SF color jitter, full flow32 plus0.2 masked VGGT cosine; native LoRA VLM and expert plus entire spatial projector; AdamW1e-4 beta.9/.95 eps1e-8 wd.01; warmup32/cosine512 clip1; eight windows per update',
            teacher=dict(source=str(SF_SOURCE/'src/vggt'),weights=str(VGGT_WEIGHTS),frozen=True,
                original_asset_receipt=teacher_asset,
                extraction='selected source windows only; three views; white teacher padding; native last-layer features and positional encoding bilinear pooling align_corners=True',
                feature_shape=[768,2048],dtype='bfloat16',storage='mlock tmpfs memory-mapped tensor cache; global128GiB accounting; released after completed run',cost='main native SF training budget'),
            adaptation_seed=2026,backend='specialized_native_openpi')
        self.reset()
        if not keep_baseline:self.release_baseline()

    def selected_state(self,parameters=None):
        import jax
        values=list(self.trainable.values()) if parameters is None else parameters
        return jax.tree.unflatten(self.tree,[self.runtime.to_jax(p) for p in values])

    def normalize(self,value,key):
        s=self.stats[key];return (value-s['q01'])/(s['q99']-s['q01']+1e-6)*2-1

    def unnormalize(self,value,key):
        s=self.stats[key];return (value+1)/2*(s['q99']-s['q01']+1e-6)+s['q01']

    def reset(self):
        self.optimizer=None;self.runtime.optimizer=None
        with torch.no_grad():
            for name,p in self.trainable.items():p.copy_(self.snapshot[name],non_blocking=True);p.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=self.config.get_optimizer_preset().build(self.trainable.values())
        assert not self.optimizer.state
        self.scheduler=self.config.get_scheduler_preset().build(self.optimizer,512)

    def batch(self,samples,training):
        state=torch.stack([s['states']['joint'] for s in samples]).to('cuda:0')
        normalized=self.normalize(state,'state');images={};padding={}
        for source,target in [('cam_head','base_0_rgb'),('cam_left_wrist','left_wrist_0_rgb'),('cam_right_wrist','right_wrist_0_rgb')]:
            pairs=list(self.image_pool.map(resize_with_mask,[s['decoded_images'][source] for s in samples]))
            images[target]=torch.stack([p[0] for p in pairs]).pin_memory().to('cuda:0',non_blocking=True)
            padding[target]=torch.stack([p[1] for p in pairs]).to('cuda:0')
        pi_batch=self.runtime.prepare_normalized(images,F.pad(normalized,(0,18)),
            [s['metadata']['instruction'] for s in samples],token_state=normalized,tokenize_state=True)
        result=dict(pi_batch=pi_batch,physical_state=state,padding=padding)
        if training:
            actions=torch.stack([s['actions']['joint'][:50] for s in samples]).to('cuda:0')
            result['normalized_actions']=F.pad(self.normalize(actions,'actions'),(0,18))
            ids=[s['metadata']['window_id'] for s in samples]
            assert all(w in self.teacher_features for w in ids),'prepare_dataset must extract native selected-window teacher first'
            result['teacher_features']=torch.stack([self.teacher_features[w][0] for w in ids]).to('cuda:0',non_blocking=True)
            result['teacher_mask']=torch.stack([self.teacher_features[w][1] for w in ids]).to('cuda:0',non_blocking=True)
        return result

    def slice_batch(self,batch,start,stop):
        from native_backends.pi_runtime import PiBatch
        b=batch['pi_batch']
        return PiBatch({k:v[start:stop] for k,v in b.images.items()},{k:v[start:stop] for k,v in b.image_masks.items()},
            b.state[start:stop],b.tokens[start:stop],b.token_mask[start:stop])

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None,baseline=False):
        import jax
        size=len(batch['physical_state']);out=[]
        if seeds is None:seeds=[int(seed)+i for i in range(size)]
        for start in range(0,size,self.microbatch):
            stop=min(size,start+self.microbatch)
            observation=self.runtime.observation(self.slice_batch(batch,start,stop))
            keys=jax.random.split(jax.random.key(0),stop-start)
            # Explicit source-window seed preserves pairing independent of grouping.
            keys=jax.vmap(jax.random.key)(jax.numpy.asarray(seeds[start:stop],dtype=jax.numpy.uint32))
            if baseline:values=self.runtime.predict_baseline(self.runtime.baseline_state,observation,keys)
            else:values=self.runtime.predict_native(self.selected_state(),self.runtime.frozen,observation,keys)
            jax.block_until_ready(values)
            out.append(self.unnormalize(torch.from_dlpack(values)[...,:14].float(),'actions'))
        return torch.cat(out,0).float()

    def release_baseline(self):
        self.runtime.baseline_state=None;self.runtime.baseline_graph=None
        if hasattr(self.runtime.predict_baseline,'clear_cache'):self.runtime.predict_baseline.clear_cache()
        self.runtime.predict_baseline=None


    def close(self):self.image_pool.shutdown()


class KinRTR0Branch(SpecializedPiBranch):
    native_fewshot_ready=False
    def __init__(self,origin,eval_root,microbatch=1):
        os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false');os.environ['JAX_PLATFORMS']='cuda'
        os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR','platform')
        sys.path[:0]=[str(CUDA_OVERLAY),str(KINRT_SOURCE/'src')]
        root=BASE_ROOTS[1] if origin=='base' else Path(eval_root)
        row=dict(model_root=str(root),params_root=str(root/'params'),format='openpi_orbax',availability='completed',
            source_root=str(KINRT_SOURCE),tokenizer_file=str(TOKENIZER),pi05=True,action_horizon=50,
            action_dim=32,max_token_len=200,model_id=15,origin=origin)
        registry=RAM/'workers'/f'kinrt_registry_{os.getpid()}.json';registry.parent.mkdir(parents=True,exist_ok=True)
        registry.write_text(json.dumps({'models':{'kinrt':row}}))
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        from native_backends.pi_runtime import load_pi
        self.runtime=load_pi('kinrt',device='cuda:0',registry=registry,backend='kinrt_native_r0')
        self.origin=origin;self.model_id=15;self.microbatch=microbatch;self.config=PiConfig()
        self.origin_asset_id='m15_base' if origin=='base' else pq.read_table(DELIVERY/'manifest.parquet/eval_allowlist_m15.parquet').to_pylist()[0]['origin_asset_id']
        self.init_path=root;self.horizon=50;self.action_width=14;self.action_mode='joint'
        self.action_contract_id='arx_x5_joint14_25Hz_physical'
        raw_stats,stats_payload=published_statistics(15)
        self.stats={key:{field:torch.tensor(value,device='cuda:0',dtype=torch.float32)
            for field,value in fields.items()} for key,fields in raw_stats.items()}
        self.joint_delta_mask=torch.ones(14,dtype=torch.bool,device='cuda:0');self.joint_delta_mask[[6,13]]=False
        self.trainable={};self.snapshot={};self.optimizer=None;self.teacher_features={};self.feature_mappings={};self.feature_paths={};self.teacher_seconds=0.
        self.image_pool=concurrent.futures.ThreadPoolExecutor(max_workers=4)
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.initialization=dict(mapping=self.runtime.mapping_receipt,statistics=raw_stats,statistics_source=stats_payload,
            native_recipe_source=str(KINRT_SOURCE/'src/openpi/training/config.py'),native_fewshot_ready=False,
            origin_asset_id=self.origin_asset_id,microbatch=microbatch,adaptation_seed=2026,backend='kinrt_native_r0',
            preprocessing='three actual RGB views; native PIL224; published fixed quantiles; tokenize14D normalized state before pad32',
            action_encoding='joint12 deltas to source current state; grippers6,13 absolute; adapt_to_pi=False',
            precision='native complete four-expert/router BF16 frozen deployment state',
            positive_k_dependency='exact published router-label mapping to corrected source frames')

    def batch(self,samples,training):
        assert not training,'KinRT positive-k awaits exact official router-label/source-frame mapping'
        return super().batch(samples,False)

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        import jax
        size=len(batch['physical_state']);out=[]
        if seeds is None:seeds=[int(seed)+i for i in range(size)]
        for start in range(0,size,self.microbatch):
            stop=min(size,start+self.microbatch)
            observation=self.runtime.observation(self.slice_batch(batch,start,stop))
            keys=jax.vmap(jax.random.key)(jax.numpy.asarray(seeds[start:stop],dtype=jax.numpy.uint32))
            value=self.runtime.predict_native(self.runtime.state,observation,keys);jax.block_until_ready(value)
            out.append(self.unnormalize(torch.from_dlpack(value)[...,:14].float(),'actions')+
                batch['physical_state'][start:stop,None,:]*self.joint_delta_mask)
        return torch.cat(out,0).float()

    def reset(self):
        self.optimizer=None;torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])


class KinRTBranch(KinRTR0Branch):
    native_fewshot_ready=True
    def __init__(self,origin,eval_root,microbatch=8,keep_baseline=False,label_receipt_path=None,inference_only=False):
        import mmap
        super().__init__(origin,eval_root,microbatch=microbatch)
        import jax
        self.fixed_inference_only=inference_only
        if inference_only:
            self.frame_mapping={};self.labels=None;self.labels_mapping=None
            self.labels_receipt=dict(status='training_only_router_supervision_not_required_for_fixed_inference',
                                     loaded=False,original_parameter_and_zero_LoRA_initialization_preserved=True)
        else:
            raise ValueError('Use inference_only=True')
        self.runtime.enable_fewshot();leaves,self.tree=jax.tree.flatten(self.runtime.selected)
        names=['.'.join(map(str,p)) for p in self.runtime.selected.flat_state()]
        self.trainable={name:torch.nn.Parameter(torch.from_dlpack(value).clone()) for name,value in zip(names,leaves)}
        self.runtime.selected=None
        self.initial_component_tensors=[torch.from_dlpack(variable.value) for path,variable in self.runtime.frozen.flat_state().items()
            if origin=='base' and any(str(part).startswith('moe') for part in path)]
        self.initial_component_bytes=sum(t.numel()*t.element_size() for t in self.initial_component_tensors)
        assert self.initial_component_bytes==(1811939328 if origin=='base' else 0)
        self.snapshot={name:p.detach().cpu().pin_memory() for name,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.last_native_loss_components={}
        self.initialization.update(mapping=self.runtime.mapping_receipt,native_fewshot_ready=True,
            initial_component_bytes=self.initial_component_bytes,
            pretrained_label_mapping_source='manifest/kinrt_source_frame_mapping.parquet',
            source_numeric_identity='manifest/kinrt_selected_numeric_identity.parquet; all34 task exemplars380800 FP32 state/action values bit equal',
            label_asset=self.labels_receipt,router_supervision_coefficient=.05,
            training='native mean32D action flow loss +0.05 hard original router class cross-entropy; native training augmentation; class weights1; uniform task queues; zero-output native LoRA trunk32/expert64 plus original full router;8windows/update; common AdamW1e-4 beta.9/.95 wd.01 warmup32/cosine512 clip1',
            precision='native full BF16 four-expert backbone; FP32 native LoRA and existing dense router; FP32 decoded physical actions')
        self.reset()
        if not keep_baseline:self.release_baseline()

    def batch(self,samples,training):
        result=SpecializedPiBranch.batch(self,samples,False)
        return result

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None,baseline=False):
        import jax
        size=len(batch['physical_state']);out=[]
        if seeds is None:seeds=[int(seed)+i for i in range(size)]
        for start in range(0,size,self.microbatch):
            stop=min(size,start+self.microbatch);observation=self.runtime.observation(self.slice_batch(batch,start,stop))
            keys=jax.vmap(jax.random.key)(jax.numpy.asarray(seeds[start:stop],dtype=jax.numpy.uint32))
            if baseline:value=self.runtime.predict_baseline(self.runtime.baseline_state,observation,keys)
            else:value=self.runtime.predict_native(self.selected_state(),self.runtime.frozen,observation,keys)
            jax.block_until_ready(value)
            out.append(self.unnormalize(torch.from_dlpack(value)[...,:14].float(),'actions')+
                batch['physical_state'][start:stop,None,:]*self.joint_delta_mask)
        return torch.cat(out,0).float()

    def reset(self):return SpecializedPiBranch.reset(self)


    def close(self):
        self.labels=None;gc.collect();self.labels_mapping.close()
        SpecializedPiBranch.close(self)
