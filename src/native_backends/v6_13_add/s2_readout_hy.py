"""Hy-UMI's actual image/instruction dual-tower prefill final norm."""
from contextlib import contextmanager
from .s2_readout import ReadoutSpec, ReadoutUnavailable, masked_mean
from .s2_readout_api import SensoryPrefixComplete


class HyObserver:
    prefix_stop_supported=True
    stop_after_record=False

    def __init__(self,native):
        if native.mid!=50:
            raise ValueError('this endpoint belongs to the frozen Hy50 graph')
        self.model=native.policy.model
        self.dual=self.model.dual_tower
        self.norm=self.dual.vlm.language_model.model.norm
        self.spec=ReadoutSpec('Hy_UMI_original_dual_tower_VLM','P3-VT',
            'exact native embed_prefix padding mask; image/history and instruction with native delimiters; separate state/action suffix excluded',
            'Tencent-Hunyuan/Hy-Embodied-0.5-VLA@af57e7507ec5964b52fdf6296741e553cbcd3288; modeling_hy_vla.py embed_prefix/sample_actions and modeling_dual_tower.py original final normalization',
            module_path='policy.model.dual_tower.vlm.language_model.model.norm')

    @contextmanager
    def capture(self,item):
        self.records=[];self.pad=None;self.in_prefill=False
        embed=self.model.embed_prefix;forward=self.dual.forward
        def embedded(*args,**kwargs):
            result=embed(*args,**kwargs)
            if self.pad is not None:
                raise ReadoutUnavailable('Hy native image/instruction prefix was constructed more than once')
            self.pad=result[1]
            return result
        def forwarded(*args,**kwargs):
            values=kwargs.get('inputs_embeds')
            previous=self.in_prefill
            self.in_prefill=bool(kwargs.get('fill_kv_cache') and isinstance(values,(list,tuple))
                and len(values)==2 and values[0] is not None and values[1] is None)
            try:
                return forward(*args,**kwargs)
            finally:
                self.in_prefill=previous
        def normalized(module,args,output):
            if not self.in_prefill:
                return
            if self.pad is None or self.records:
                raise ReadoutUnavailable('Hy exact initial prefill/mask identity differs')
            self.records.append(masked_mean(output,self.pad))
            if self.stop_after_record:
                raise SensoryPrefixComplete()
        self.model.embed_prefix=embedded;self.dual.forward=forwarded
        handle=self.norm.register_forward_hook(normalized)
        try:
            yield self
        finally:
            handle.remove();self.model.embed_prefix=embed;self.dual.forward=forward
            self.in_prefill=False

    def value(self):
        if len(self.records)!=1:
            raise ReadoutUnavailable('Hy actual visual/language final-norm output was not observed once')
        return self.records[0]


def build(native):
    observer=HyObserver(native)
    return observer,observer.spec
