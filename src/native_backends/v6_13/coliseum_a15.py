"""A1.5 base with G2 statistics and input mapping."""
from contextlib import nullcontext
import json
import torch
from . import ROOT

class Native:
    def __init__(self,mid=10,bench='robocoliseum',board='instruction'):
        if mid!=10 or bench!='robocoliseum':raise ValueError('registered A1.5 G2 profile required')
        profile=next(r for r in json.loads((ROOT/'manifest/coliseum_additional_profiles.json').read_text())['profiles'] if r['model_id']==mid and r['board']==board)
        from .core import bootstrap
        bootstrap()
        from native_backends.v6_12.physical_change.runtime import Native as Existing
        old=Existing(mid,bench);a=old.adapter
        stats=json.loads(open(ROOT/profile['stats']).read())[profile['stats_key']]
        width=profile['native_state_dim']
        a.stats={k:{name:torch.tensor(values[name],device='cuda',dtype=torch.float32) for name in ('mean','std')} for k,values in stats.items() if k in ('observation.state','action')}
        if any(s['mean'].numel()!=width for s in a.stats.values()):raise RuntimeError('published G2 statistics width differs from registered input')
        a.native_indices=torch.tensor(profile['effective_model_indices'],device='cuda',dtype=torch.long)
        a.action_width=width;a.action_contract_id=f'G2_A15_{board}_native_normalized_joint{width}'
        a.initialization.update(normalization='published g2a_sim mean/std+1e-6 before zero padding32',statistics_source=profile['stats'],
            statistics_fit_on_current_holdout=False,board=board,input_profile=profile,physical_decode='normalized native output')
        self.adapter=a;self.policy=a.policy.eval().requires_grad_(False);self.model=a.policy;self.hidden=old.hidden;self.reader=old.reader
        self.hidden.effective_width=width
        self.mid=mid;self.bench=bench;self.board=board;self.profile=profile;self.checkpoint=str(a.init_path)
        self.order=torch.tensor(profile['raw_to_native_order'],device='cuda',dtype=torch.long)
        self.init_scope='action_pretrained_base: existing original A1.5 actor and native action expert; no G2 target parameters'
        self.contract=self.hidden.generation_contract()
        self.contract.update(benchmark=bench,board=board,base_stage='action_pretrained_base',effective_channels=profile['effective_model_indices'],
            normalization='published board-specific g2a_sim state mean/std+1e-6; state normalize before pad32; original state/3 discrete tokens',
            state_action_stats_source=profile['stats'],input_profile=profile,source_checkpoint=self.checkpoint,
            physical_action_contract='normalized native G2 action space',
            input_bridge_status=profile['status'],last_native_output_identity='actual normalized native action50x32',
            input_robot_state_order=profile['native_state_action_order'])
        self.native_math_flags=old.native_math_flags

    def remap(self,item):
        if item['metadata'].get('board')!=self.board:raise ValueError('A1.5 G2 board differs from frozen native profile')
        state=item['states']['joint'].cuda().index_select(-1,self.order)
        actions=dict(item['actions'])
        if 'joint' in actions:actions['joint']=actions['joint'].cuda().index_select(-1,self.order)
        # Inference uses current images, state, and instruction with the 50-slot sampler.
        return dict(item,states=dict(item['states'],joint=state),actions=actions)

    def run(self,item,seed,capture=True):
        self.last_native_output=None;item=self.remap(item);item['metadata']['evaluation_seed']=seed
        batch=self.adapter.batch([item],False)
        old_flags=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=self.native_math_flags
        try:
            torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
            with torch.no_grad(),self.hidden.capture() if capture else nullcontext(),self.reader.capture(batch,[item['metadata']['instruction']]):
                with torch.autocast('cuda',dtype=torch.bfloat16):out=self.policy.predict_action_chunk(batch[0][0])
            self.last_native_output=out.detach().clone()
            Z={mask:v[0].detach().float() for (name,mask),(v,diag) in self.reader.records.items() if name=='P3-VT'}
            return None,Z,list(self.hidden.nodes),list(self.hidden.noises)
        finally:torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=old_flags
