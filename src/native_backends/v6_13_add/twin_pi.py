"""Canonical PI bases using the author's real Aloha14 input recipe."""
import json
import torch
from . import ROOT,TMP_ROOT

class Native:
    def __init__(self,mid,bench='robotwin',board=None):
        if mid not in (1,4) or bench!='robotwin':raise ValueError('native Aloha14 PI Twin profile required')
        from native_backends.v6_12 import pi
        from native_backends.v6_12.physical_change.runtime import Native as Legacy
        doc=json.loads((TMP_ROOT/'pi_twin_norm/norm_stats.json').read_text())
        original=pi.published_statistics
        pi.published_statistics=lambda m:(doc['norm_stats'],{'document':{'norm_stats':doc['norm_stats']},'source':'current original Aloha14 independent source reconstruction'})
        try:native=Legacy(mid,bench)
        finally:pi.published_statistics=original
        self.__dict__.update(native.__dict__)
        adapter=self.adapter
        original_batch=adapter.batch
        global_stats=adapter.stats
        tasks={task:{k:{name:torch.tensor(values,device='cuda',dtype=torch.float32) for name,values in fields.items()} for k,fields in stats.items()} for task,stats in doc['per_task_norm_stats'].items()}
        def batch(items,training):
            if training:raise RuntimeError('this run captures base first NFE only')
            if len(items)!=1:raise ValueError('native single-observation inference identity')
            adapter.stats=global_stats if mid==1 else tasks[items[0]['metadata']['task_id']]
            return original_batch(items,False)
        adapter.batch=batch
        adapter.initialization.update(benchmark='robotwin',native_input_recipe=doc['source_recipe'],source_recipe_revision=doc['source_recipe_revision'],
            normalization_source=str(TMP_ROOT/'pi_twin_norm/norm_stats.json'),normalization_reconstructed=True,
            normalization_scope='joint-training global' if mid==1 else 'single-task native per-task',adapt_to_pi=False)
        self.contract.update(benchmark=bench,state_action_stats_source=str(TMP_ROOT/'pi_twin_norm/norm_stats.json'),
            normalization_reconstructed=True,published_original_norm=False,normalization_source_episode_disjoint=True,
            native_input_recipe=doc['source_recipe'],source_recipe_revision=doc['source_recipe_revision'],
            physical_action_contract='Aloha six joints and gripper per arm; twelve joint deltas and absolute grippers',
            normalization_scope='joint-training global' if mid==1 else 'single-task native per-task')
        self.init_scope='action_pretrained_base; canonical PI parameters, original RoboTwin Aloha14 transform, native statistics'
        self.policy=adapter.policy;self.model=self.policy

    def run(self,item,seed,capture=True):
        from native_backends.v6_12.physical_change.runtime import Native as Legacy
        return Legacy.run(self,item,seed,capture)
