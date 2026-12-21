"""Paired native PI RoboDojo branches with the published target processor.

The pinned training recipe uses absolute grippers and joint-angle deltas
relative to the observed source state. PI0 uses z-scores, PI05 quantiles.
The same published target statistics and processor serve both origins.
"""
from __future__ import annotations
from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
import concurrent.futures
import json
import math
import os
from pathlib import Path
import torch
import torch.nn.functional as F
from .common import DATA, DELIVERY, RAM, ROOT, pq

SOURCE = ROOT/'sources/XPolicyLab'
FAST_SOURCE = DATA/'pi05/openpi'
BASE_ROOTS = {
    1: DATA/'foundation/assets/pi05_base_gcs',
    4: ROOT/'base_assets/pi0_base_ms_masheng',
}
TOKENIZER = DATA/'tokenizers/paligemma_tokenizer.model'


class PiConfig:
    optimizer_grad_clip_norm = 1.
    def get_optimizer_preset(self):
        class Preset:
            def build(self, parameters):
                return torch.optim.AdamW(list(parameters), lr=1e-4,
                    betas=(.9,.95), eps=1e-8, weight_decay=.01)
        return Preset()
    def get_scheduler_preset(self):
        class Preset:
            def build(self, optimizer, steps):
                assert steps == 512
                def factor(s):
                    u=s+1
                    return u/32 if u<=32 else .1+.9*(1+math.cos(math.pi*min(1.,(u-32)/480)))/2
                return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return Preset()


def published_statistics(model_id):
    payload={"document":json.loads((DELIVERY/f"m{model_id:02d}.json").read_text())}
    stats=payload['document']['norm_stats']
    assert set(stats)=={'state','actions'}
    assert all(len(stats[key][field])==14 for key in stats for field in ('mean','std','q01','q99'))
    return stats, payload


def endpoint_registry(model_id, origin, eval_root):
    assert model_id in (1,4) and origin in ('base','eval')
    pi05=model_id==1
    name=f'v6_12_{"pi05" if pi05 else "pi0"}_{origin}'
    root=Path(eval_root) if origin=='eval' else BASE_ROOTS[model_id]
    row=dict(model_root=str(root), format='openpi_orbax', availability='completed',
        params_root=str(root/'params'), assets_root=str(root/'assets'),
        source_root=str(FAST_SOURCE), tokenizer_file=str(TOKENIZER),
        pi05=pi05, action_horizon=50, action_dim=32,
        max_token_len=200 if pi05 else 48, origin=origin,
        training_seed=0 if origin=='eval' else None,
        training_step=(59999 if pi05 else 60000) if origin=='eval' else None)
    path=RAM/'workers'/f'pi_registry_{os.getpid()}.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps({'models':{name:row}}))
    return name,path


def resize_native_pil(image):
    """Exact published PIL image transform; NumPy only exposes the image buffer."""
    from PIL import Image
    assert image.dtype==torch.uint8 and image.ndim==3 and image.shape[0]==3
    im=Image.fromarray(image.permute(1,2,0).contiguous().numpy())
    width,height=im.size
    if (width,height)!=(224,224):
        ratio=max(width/224,height/224)
        nw,nh=int(width/ratio),int(height/ratio)
        resized=im.resize((nw,nh),resample=Image.Resampling.BILINEAR)
        im=Image.new(resized.mode,(224,224),0)
        im.paste(resized,(max(0,int((224-nw)/2)),max(0,int((224-nh)/2))))
    return torch.frombuffer(bytearray(im.tobytes()),dtype=torch.uint8).reshape(224,224,3)


class PiBranch:
    def __init__(self, origin, eval_root, model_id=1, microbatch=2):
        assert microbatch in (1,2,4,8)
        os.environ['JAX_PLATFORMS']='cpu'
        os.environ['FR3_PI_FAST_SOURCE']=str(FAST_SOURCE)
        from native_backends.pi_runtime import load_pi
        name,registry=endpoint_registry(model_id,origin,eval_root)
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.runtime=load_pi(name,device='cuda:0',registry=registry,backend='robodojo_orbax_torch')
        self.policy=self.runtime.model
        self.origin=origin;self.model_id=model_id;self.microbatch=microbatch
        origin_metadata=DELIVERY/'manifest.parquet/base_asset_pi0_mirror.parquet'
        self.origin_asset_id=(pq.read_table(origin_metadata).to_pylist()[0]['origin_asset_id']
            if model_id==4 and origin=='base' and origin_metadata.exists()
            else 'local_base:'+str(BASE_ROOTS[model_id]) if model_id==4 and origin=='base'
            else f'm{model_id:02d}_base' if origin=='base' else
            pq.read_table(DELIVERY/f'manifest.parquet/eval_allowlist_m{model_id:02d}.parquet').to_pylist()[0]['origin_asset_id']
            if (DELIVERY/f'manifest.parquet/eval_allowlist_m{model_id:02d}.parquet').exists()
            else 'public_eval:'+str(Path(eval_root).resolve()))
        self.config=PiConfig();self.horizon=50;self.action_width=14;self.action_mode='joint'
        self.action_contract_id='arx_x5_joint14_25Hz_physical'
        raw_stats,stats_payload=published_statistics(model_id)
        self.stats={k:{f:torch.tensor(v,dtype=torch.float32,device='cuda:0')
            for f,v in fields.items()} for k,fields in raw_stats.items()}
        self.stats_payload=stats_payload
        self.joint_delta_mask=torch.ones(14,dtype=torch.bool,device='cuda:0')
        self.joint_delta_mask[[6,13]]=False
        self.trainable={n:p for n,p in self.policy.named_parameters() if p.requires_grad}
        assert self.trainable and all('paligemma_with_expert.paligemma.' not in n for n in self.trainable)
        self.snapshot={n:p.detach().to('cpu',copy=True).pin_memory() for n,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.init_path=BASE_ROOTS[model_id] if origin=='base' else Path(eval_root)
        self.image_pool=concurrent.futures.ThreadPoolExecutor(max_workers=4)
        self.initialization=dict(mapping=self.runtime.mapping_receipt,
            origin_asset_id=self.origin_asset_id,community_fallback=model_id==4 and origin=='base',
            historical_origin_metadata_available=origin_metadata.exists() if model_id==4 and origin=='base' else None,
            community_byte_equivalence='not_certified_independent_origin' if model_id==4 and origin=='base' else None,
            statistics=raw_stats, statistics_source=stats_payload,
            native_recipe_source=str(SOURCE/f'policy/{"Pi_05" if model_id==1 else "Pi_0"}/openpi/src/openpi/training/config.py'),
            preprocessing='native PIL BILINEAR224 preserve aspect with black padding; 3 RGB cameras; no joint flips; published fixed stats; tokenize14 before pad32',
            normalization='quantile' if model_id==1 else 'zscore',
            action_encoding='joint12 delta to current source state; gripper channels6,13 absolute',
            training='FP32 action expert/projections; frozen BF16 VLM; native Torch flow objective and Torch train augmentations; cumulative8 windows; AdamW1e-4 beta.9/.95 eps1e-8 wd.01 warmup32 cosine512;clip1',
            adaptation_seed=2026, backend='robodojo_orbax_torch', microbatch=microbatch)
        self.reset()

    def normalize(self,value,key):
        stats=self.stats[key]
        if self.model_id==1:return (value-stats['q01'])/(stats['q99']-stats['q01']+1e-6)*2-1
        return (value-stats['mean'])/(stats['std']+1e-6)

    def unnormalize(self,value,key):
        stats=self.stats[key]
        if self.model_id==1:return (value+1)/2*(stats['q99']-stats['q01']+1e-6)+stats['q01']
        return value*(stats['std']+1e-6)+stats['mean']

    def reset(self):
        self.optimizer=None;self.runtime.optimizer=None
        with torch.no_grad():
            for name,p in self.trainable.items():p.copy_(self.snapshot[name],non_blocking=True);p.grad=None
        torch.cuda.synchronize()
        torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=self.config.get_optimizer_preset().build(self.trainable.values())
        assert not self.optimizer.state
        self.scheduler=self.config.get_scheduler_preset().build(self.optimizer,512)

    def batch(self,samples,training):
        state=torch.stack([s['states']['joint'] for s in samples]).to('cuda:0')
        normalized=self.normalize(state,'state')
        images={}
        for source,target in [('cam_head','base_0_rgb'),('cam_left_wrist','left_wrist_0_rgb'),('cam_right_wrist','right_wrist_0_rgb')]:
            images[target]=torch.stack(list(self.image_pool.map(resize_native_pil,
                [s['decoded_images'][source] for s in samples]))).pin_memory().to('cuda:0',non_blocking=True)
        prompts=[s['metadata']['instruction'] for s in samples]
        pi_batch=self.runtime.prepare_normalized(images,F.pad(normalized,(0,18)),prompts,
            token_state=normalized,tokenize_state=self.model_id==1)
        result={'pi_batch':pi_batch,'physical_state':state}
        if training:
            actions=torch.stack([s['actions']['joint'][:50] for s in samples]).to('cuda:0')
            encoded=actions-state[:,None,:]*self.joint_delta_mask
            result['normalized_actions']=F.pad(self.normalize(encoded,'actions'),(0,18))
        return result

    def slice_batch(self,batch,start,stop):
        from native_backends.pi_runtime import PiBatch
        b=batch['pi_batch']
        return PiBatch({k:v[start:stop] for k,v in b.images.items()},
            {k:v[start:stop] for k,v in b.image_masks.items()},
            b.state[start:stop],b.tokens[start:stop],b.token_mask[start:stop])

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        size=len(batch['physical_state'])
        if seeds is None:seeds=[int(seed)+i for i in range(size)]
        result=[]
        for start in range(0,size,self.microbatch):
            stop=min(size,start+self.microbatch)
            noise=torch.stack([torch.randn((50,32),device='cuda:0',dtype=torch.float32,
                generator=torch.Generator(device='cuda:0').manual_seed(int(s))) for s in seeds[start:stop]])
            value=self.runtime.predict(self.slice_batch(batch,start,stop),noise=noise)[:,:,:14].float()
            result.append(self.unnormalize(value,'actions')+
                batch['physical_state'][start:stop,None,:]*self.joint_delta_mask)
        return torch.cat(result,0).float()


    def close(self):self.image_pool.shutdown()
