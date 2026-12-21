"""Canonical PI bases with official RoboColiseum G2 input/normalization recipe."""
from contextlib import contextmanager
import json
import torch
import torch.nn.functional as F
from . import CACHE

def raw_state(item,width=16):
    for key in ('coliseum21','coliseum16','coliseum','joint'):
        x=item['states'].get(key)
        if x is not None and x.numel()==width:return x.cuda().float()
    raise ValueError('RoboColiseum G2 requires fourteen arm joints and two real grippers')

class Native:
    def __init__(self,mid,bench,board='instruction'):
        if mid not in (1,4) or bench!='robocoliseum':raise ValueError('Coliseum instruction/robust PI profile only')
        if board not in ('instruction','robust','spatial','manip'):raise ValueError('unregistered official Coliseum board')
        if board=='manip' and mid==4:raise ValueError('PI0 manipulation statistics are not configured')
        width=21 if board=='manip' else 16;horizon=30 if board=='manip' else 50
        effective=list(range(16))+([20] if board=='manip' else [])
        from .core import bootstrap
        bootstrap()
        from native_backends.v6_12 import pi as pi_module
        from native_backends import pi_robodojo_runtime as runtime_module
        from native_backends.v6_12.pi import PiBranch
        from native_backends.v6_12.generation_target.native_capture import PiGenerationCapture
        from native_backends.v6_12.supplement.readout import PiReadout
        original_registry=pi_module.endpoint_registry
        def registry(*args,**kwargs):
            name,path=original_registry(*args,**kwargs);payload=json.loads(path.read_text())
            payload['models'][name]['action_horizon']=horizon
            if board=='manip':payload['models'][name]['max_token_len']=220
            path.write_text(json.dumps(payload));return name,path
        original_runtime=runtime_module.RoboDojoOrbaxTorchRuntime
        class ColiseumRuntime(original_runtime):
            def validate_asset(self,row):
                if row['origin']!='base' or row['action_horizon']!=horizon:
                    raise ValueError('Coliseum requires canonical base and published board horizon')
                # Preserve all original family, format and canonical-path validation;
                # the published Coliseum configuration supplies its own horizon.
                super().validate_asset(dict(row,action_horizon=50))
        pi_module.endpoint_registry=registry
        runtime_module.RoboDojoOrbaxTorchRuntime=ColiseumRuntime
        try:self.adapter=PiBranch('base',CACHE/'runtime/coliseum_pi',model_id=mid,microbatch=1)
        finally:
            pi_module.endpoint_registry=original_registry
            runtime_module.RoboDojoOrbaxTorchRuntime=original_runtime
        a=self.adapter;a.horizon=horizon
        profile={'instruction':'pi05_coliseum_recipe','robust':'pi05_coliseum_recipe','spatial':'pi05_coliseum_spatial_recipe','manip':'pi05_coliseum_manipulation_recipe'}[board]
        stats_path=CACHE/f'models/{profile}/norm_stats.json'
        raw=json.loads(stats_path.read_text())['norm_stats']
        a.stats={key:{name:torch.tensor(value,device='cuda',dtype=torch.float32) for name,value in fields.items() if value is not None} for key,fields in raw.items()}
        a.stats_payload=stats_path;a.joint_delta_mask=torch.zeros(32,device='cuda',dtype=torch.bool)
        a.joint_delta_mask[:14]=True
        if board=='manip':a.joint_delta_mask[20]=True
        state_mask=torch.ones(32,device='cuda',dtype=torch.bool);state_mask[effective]=False
        if board=='manip':state_mask[14:16]=True
        action_mask=torch.ones(32,device='cuda',dtype=torch.bool);action_mask[effective]=False
        a.action_width=width;a.action_contract_id=f'G2_omnipicker_official_go1_{board}_input'
        normalization='official32-dimensional quantiles' if mid==1 else 'official32-dimensional zscore'
        a.initialization.update(normalization=normalization,statistics_source=str(stats_path),
            preprocessing='official Go1Inputs: joint14+left/right effector, pad32 before quantile normalization, tokenize full normalized32, three real cameras',
            statistics_fit_on_current_holdout=False,robot='G2_omnipicker',state_dim=width,action_dim=width,board=board)
        from native_backends.v6_12.pi import resize_native_pil
        def batch(samples,training):
            states=torch.stack([raw_state(s,width) for s in samples]);padded=F.pad(states,(0,32-width))
            padded=padded.masked_fill(state_mask,0);normalized=a.normalize(padded,'state')
            images={}
            for source,target in [('cam_head','base_0_rgb'),('cam_left_wrist','left_wrist_0_rgb'),('cam_right_wrist','right_wrist_0_rgb')]:
                images[target]=torch.stack([resize_native_pil(s['decoded_images'][source].cpu()) for s in samples]).cuda()
            b=a.runtime.prepare_normalized(images,normalized,[s['metadata']['instruction'] for s in samples],token_state=normalized,tokenize_state=mid==1)
            out=dict(pi_batch=b,physical_state=states)
            if training:
                actions=torch.stack([s['actions'][f'coliseum{width}'][:horizon] for s in samples]).cuda()
                out['normalized_actions']=a.normalize(F.pad(actions,(0,32-width)).masked_fill(action_mask,0)-padded[:,None]*a.joint_delta_mask,'actions')
            return out
        @torch.no_grad()
        def predict(batch,seed=None,seeds=None):
            seeds=seeds or [seed]
            noise=torch.stack([torch.randn(horizon,32,device='cuda',generator=torch.Generator(device='cuda').manual_seed(int(s))) for s in seeds])
            value=a.runtime.predict(batch['pi_batch'],noise=noise)
            full=a.unnormalize(value.float(),'actions')
            return (full+F.pad(batch['physical_state'],(0,32-width))[:,None]*a.joint_delta_mask)[...,:width]
        a.batch=batch;a.predict=predict
        class Capture(PiGenerationCapture):
            def native_to_physical(self,U,item):
                full=a.unnormalize(U.float(),'actions')+F.pad(raw_state(item,width),(0,32-width))[None,None]*a.joint_delta_mask
                return full[...,:width]
            def expert_native(self,item):
                actions=item['actions'][f'coliseum{width}'][:horizon].cuda()
                return a.normalize(F.pad(actions,(0,32-width)).masked_fill(action_mask,0)-F.pad(raw_state(item,width),(0,32-width))[None]*a.joint_delta_mask,'actions')
        self.hidden=Capture(a,mid);self.hidden.effective_width=len(effective);self.reader=PiReadout(a)
        self.mid=mid;self.bench=bench;self.policy=a.policy;self.model=a.policy;self.mode='joint16'
        self.checkpoint=str(a.init_path);self.init_scope='action_pretrained_base; canonical base weights with official G2 benchmark input recipe'
        self.contract=self.hidden.generation_contract()
        self.contract.update(benchmark=bench,board=board,native_horizon=horizon,effective_channels=effective,padding_channels=[v for v in range(32) if v not in effective],
            physical_action_contract='G2 arm14 delta to current observed joint; grippers14/15 absolute; original full Q32',
            state_action_stats_source=str(stats_path),normalization=normalization,
            preprocessing_source=str(CACHE/'asset_metadata/coliseum_pi_src_openpi_training_config.py'),
            official_recipe=('pi05' if mid==1 else 'pi0')+{'instruction':'_genie_sim_instruction_and_robust_20260526','robust':'_genie_sim_instruction_and_robust_20260526','spatial':'_genie_sim_spatial_20260528' if mid==1 else '_genie_sim_spatial_20260518','manip':'_genie_sim_manip_20260613'}[board],
            state_mask_zero_channels=state_mask.nonzero().flatten().tolist(),action_mask_zero_channels=action_mask.nonzero().flatten().tolist())
    def run(self,item,seed,capture=True):
        item['metadata']['evaluation_seed']=seed
        batch=self.adapter.batch([item],False)
        context=self.hidden.capture() if capture else __import__('contextlib').nullcontext()
        with torch.no_grad(),context,self.reader.capture(batch,[item['metadata']['instruction']]):
            R=self.adapter.predict(batch,seeds=[seed])
        Z={mask:v[0].detach().float() for (name,mask),(v,diag) in self.reader.records.items() if name=='P3-VT'}
        return R,Z,list(self.hidden.nodes) if capture else [],list(self.hidden.noises) if capture else []
