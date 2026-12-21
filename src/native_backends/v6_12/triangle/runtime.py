"""Native model adapters with per-benchmark protocol selection."""
import importlib
from pathlib import Path
from ..common import DELIVERY


def branch(mid,origin,eval_root,*,fixed_inference=True):
    microbatch=1
    modules={2:('xvla','XVLABranch'),3:('m03','MolmoBranch'),5:('groot','GrootBranch'),
        8:('intern_a1','InternA1Branch'),9:('galaxea_g0','G0Branch'),10:('intern_a15','InternA15Branch'),
        11:('g05','G05Branch'),12:('go1','GO1Branch'),13:('dm0','DM0Branch'),
        14:('pi_specialized','SpecializedPiBranch'),15:('pi_specialized','KinRTBranch')}
    if mid in (1,4):
        from ..pi import PiBranch
        return PiBranch(origin,eval_root,model_id=mid,microbatch=microbatch)
    mod,name=modules[mid];module=importlib.import_module('native_backends.v6_12.'+mod)
    cls=getattr(module,name)
    kwargs={} if mid==2 else dict(microbatch=microbatch)
    # Capture the prefix and action from one forward pass.
    if mid in (3,9,11,13):kwargs['enable_eval_graph']=False
    if mid==15:kwargs['inference_only']=True
    adapter=cls(origin,eval_root,**kwargs)
    if mid==2:
        adapter.initialization=dict(origin=origin,checkpoint=str(adapter.init_path),microbatch=1)
    return adapter


def tap(adapter,mid):
    if mid in (14,15):
        from .jax_readout import JaxPrefixReadout
        return JaxPrefixReadout(adapter,mid)
    from ..supplement import readout
    old={1:readout.PiReadout,2:readout.XVLAReadout,4:readout.PiReadout,5:readout.GrootReadout,
         9:readout.G0Readout,11:readout.G05Readout}
    if mid in old:return old[mid](adapter)
    from .readout import NativePrefixReadout
    return NativePrefixReadout(adapter,mid)


def native_batch(adapter,mid,items):
    batch=adapter.batch(items,False)
    if mid==11:
        batch=adapter.collate(batch)
        for key in ('action','action_is_pad','gt_action'):batch.pop(key,None)
    return batch


def predict_captured(adapter,mid,tap,items):
    import torch
    if len(items)>1:
        # Run one query per call and clear hooks between queries to match single-query attention.
        results=[predict_captured(adapter,mid,tap,[item]) for item in items]
        keys=set.intersection(*(set(features) for _,features in results))
        features={key:(torch.cat([result[key][0] for _,result in results]),
                      {name:torch.cat([result[key][1][name] for _,result in results])
                       for name in results[0][1][key][1]}) for key in keys}
        return torch.cat([value for value,_ in results]),features
    batch=native_batch(adapter,mid,items);seeds=[s['metadata']['evaluation_seed'] for s in items]
    if mid in (14,15):
        with torch.random.fork_rng(devices=[0]):return tap.predict(batch,items)
    with torch.random.fork_rng(devices=[0]):
        with tap.capture(batch,[s['metadata']['instruction'] for s in items]):
            if mid==11:
                torch.manual_seed(seeds[0]);torch.cuda.manual_seed_all(seeds[0])
                with torch.autocast('cuda',dtype=torch.bfloat16):result=adapter.policy.predict_action(batch,action_source='fm')
                from ..g05 import physical_chunk
                values=physical_chunk(adapter.processor,result['action'].float().cpu(),batch['proprio'].cpu()).cuda()
            else:values=adapter.predict(batch,seeds=seeds)
    calls=getattr(tap,'prefix_calls',getattr(tap,'joint_captures',None))
    if tap.handles or calls!=1:raise RuntimeError(('prefix capture lifecycle',mid,calls))
    return values,{key:(value.clone(),{k:v.clone() for k,v in diag.items()}) for key,(value,diag) in tap.records.items()}
