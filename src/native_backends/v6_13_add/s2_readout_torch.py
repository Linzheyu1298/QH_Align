"""Explicit native sensory endpoints that have no inherited P3 reader."""
from contextlib import contextmanager
import torch
from .s2_readout import ReadoutSpec, ReadoutUnavailable, resolve, masked_mean, tensor_output
from .s2_readout_api import SensoryPrefixComplete


BACKBONE_IDS = {5, 25, 27, 30}
QWEN_IDS = {19, 34, 47}
QWEN_PATHS = {19: ('vlm',), 34: ('qwen_vl_interface.model',), 47: ('qwen_vl_interface.model',)}


class BackboneObserver:
    """Exact return consumed by the original action head, before its vlln."""
    def __init__(self, native):
        policy = getattr(native, 'policy', None)
        if policy is None:
            policy = native.model
        self.module = policy.backbone
        self.spec = ReadoutSpec('GR_native_backbone',
            'backbone return: backbone_features before action-head vlln',
            'backbone_attention_mask',
            'author extract_7feat_groot.py P3-VT; native backbone.forward return',
            module_path='policy.backbone')

    @contextmanager
    def capture(self, item):
        self.records = []
        def observed(module, args, output):
            if self.records:
                return
            hidden = output['backbone_features']
            mask = output.get('backbone_attention_mask', output.get('attention_mask'))
            if mask is None:
                raise ReadoutUnavailable('native backbone return lacks its true attention mask')
            self.records.append(masked_mean(hidden, mask))
            if getattr(self, 'stop_after_record', False):
                raise SensoryPrefixComplete()
        handle = self.module.register_forward_hook(observed)
        try:
            yield self
        finally:
            handle.remove()

    def value(self):
        if len(self.records) != 1:
            raise ReadoutUnavailable('native backbone was not evaluated exactly at one observable sensory endpoint')
        return self.records[0]


class QwenObserver:
    """Actual Qwen final norm, with outer model's actual input attention."""
    def __init__(self, native):
        policy = getattr(native, 'policy', None)
        if policy is None:
            policy = native.model
        mid = native.mid
        failures = []
        for path in QWEN_PATHS[mid]:
            try:
                self.outer = resolve(policy, path)
                self.outer_path = path
                break
            except AttributeError:
                failures.append(path)
        else:
            raise ReadoutUnavailable(f'm{mid} exact native Qwen paths absent: {failures}')
        for path in ('model.language_model.norm', 'language_model.norm', 'model.model.language_model.norm'):
            try:
                self.norm = resolve(self.outer, path)
                self.norm_path = self.outer_path + '.' + path
                break
            except AttributeError:
                continue
        else:
            raise ReadoutUnavailable('native Qwen final norm is absent in its declared source graph')
        self.spec = ReadoutSpec('Qwen_native_VLA', 'native language final norm output',
            'actual outer attention_mask; genuine image and instruction prompt tokens',
            'explicit original Qwen multimodal prefill consumed by native action conditioning',
            module_path=self.norm_path)
        self.native = native
        # VLAct Twin client sends only image and language (no state); pool the multimodal prefix.
        self.strict_task = mid in (19, 44, 46)
        if self.strict_task:
            self.spec = ReadoutSpec('Qwen_native_VLA', 'native language final norm output',
                'actual image-token mask plus verified task token span; serialized state excluded',
                'explicit native Qwen prefill; independent actual instruction-token alignment',
                module_path=self.norm_path)
        if mid in (122, 123):
            self.spec = ReadoutSpec('Qwen_native_VLA', 'native language final norm output',
                'actual nonpadding image/instruction prefix including author CoT prompt; frozen client omits optional state before native Qwen inference',
                'twin_vlact.Native.prepare returns only image and lang; both original VLAct variants consume this same observation-only client contract',
                module_path=self.norm_path)

    @contextmanager
    def capture(self, item):
        self.records = []
        self.metadata = None
        def before(module, args, kwargs):
            if self.metadata is not None:
                return
            ids = kwargs.get('input_ids')
            if ids is None and args and isinstance(args[0], dict):
                values = args[0]
                ids = values.get('input_ids')
                mask = values.get('attention_mask')
            else:
                mask = kwargs.get('attention_mask')
                if ids is None and args and isinstance(args[0], torch.Tensor):
                    ids = args[0]
            if not isinstance(ids, torch.Tensor) or not isinstance(mask, torch.Tensor) or mask.ndim != 2:
                raise ReadoutUnavailable('actual Qwen input_ids/2D attention mask missing')
            self.metadata = (ids, mask.bool())
        def after(module, args, output):
            if self.records:
                return
            if self.metadata is None:
                raise ReadoutUnavailable('native outer prefill metadata was not observed')
            ids, mask = self.metadata
            hidden = tensor_output(output)
            if hidden.shape[:2] != mask.shape:
                raise ReadoutUnavailable('Qwen prefix token layout differs from its real input mask')
            if self.strict_task:
                from native_backends.v6_12.triangle.readout import exact_task_mask
                tokenizer = None
                for path in ('processor.tokenizer', 'adapter.processor.tokenizer',
                             'policy.qwen_vl_interface.processor.tokenizer'):
                    try:
                        tokenizer = resolve(self.native, path)
                        break
                    except AttributeError:
                        continue
                if tokenizer is None:
                    raise ReadoutUnavailable('original native tokenizer required to exclude serialized state tokens')
                task = exact_task_mask(ids, tokenizer, item['metadata']['instruction'])
                image_id = getattr(self.outer.config, 'image_token_id', None)
                if task is None or image_id is None:
                    raise ReadoutUnavailable('native image/instruction token identity unresolved')
                mask = ((ids == image_id) | task) & mask
            self.records.append(masked_mean(hidden, mask))
        # Spirit calls qwen.forward(...) directly, bypassing Module.__call__
        # and its pre-hooks. Observe the actual forward entry for both native
        # styles without changing the original function or its operands.
        original_forward = self.outer.forward
        def forwarded(*args, **kwargs):
            before(self.outer, args, kwargs)
            return original_forward(*args, **kwargs)
        self.outer.forward = forwarded
        handles = [self.norm.register_forward_hook(after)]
        try:
            yield self
        finally:
            self.outer.forward = original_forward
            for handle in handles:
                handle.remove()

    def value(self):
        if len(self.records) != 1:
            raise ReadoutUnavailable('native Qwen perception endpoint missing')
        return self.records[0]


class RDTConditionObserver:
    def __init__(self, native):
        self.native = native
        self.policy = native.policy
        self.spec = ReadoutSpec('separate_native_visual_text_encoders',
            'native_observation_condition', 'image and actual nonpadding language tokens',
            'RDTRunner.adapt_conditions original returned lang/img tensors; state output excluded',
            module_path='policy.adapt_conditions')

    @contextmanager
    def capture(self, item):
        self.records = []
        batch = self.native.batch(item)
        mask = batch['lang_attn_mask'].bool()
        original = self.policy.adapt_conditions
        def observed(lang_tokens, img_tokens, state_tokens):
            result = original(lang_tokens, img_tokens, state_tokens)
            if not self.records:
                lang, image, _ = result
                image_mask = torch.ones(image.shape[:2], dtype=torch.bool, device=image.device)
                self.records.append(masked_mean(torch.cat((image, lang), 1),
                                                torch.cat((image_mask, mask), 1)))
            return result
        self.policy.adapt_conditions = observed
        try:
            yield self
        finally:
            self.policy.adapt_conditions = original

    def value(self):
        if len(self.records) != 1:
            raise ReadoutUnavailable('actual native RDT sensory conditions were not observed')
        return self.records[0]


class ExternalAcceptedReader:
    """Install an existing exact reader around a new deployment-only wrapper."""
    def __init__(self, native):
        self.native = native
        self.mid = native.mid
        if self.mid in (8, 10):
            from native_backends.v6_12.triangle.readout import NativePrefixReadout
            self.reader = NativePrefixReadout(native.adapter, self.mid)
        elif self.mid == 11:
            from native_backends.v6_12.supplement.readout import G05Readout
            self.reader = G05Readout(native)
        else:
            raise ValueError(self.mid)
        self.spec = ReadoutSpec('accepted_explicit_native_VLA_reader', 'P3-VT',
            'image_task_span', 'existing explicit family mask and initial native VLM output; deployment-only wrapper retains same original model')

    @contextmanager
    def capture(self, item):
        batch = self.native.batch(item)
        if self.mid in (8, 10):
            batch = [(batch, None)]
        with self.reader.capture(batch, [item['metadata']['instruction']]):
            yield self

    def value(self):
        result = self.reader.records.get(('P3-VT', 'image_task_span'))
        if result is None:
            raise ReadoutUnavailable('explicit native image/instruction mask did not align')
        return result


class DM05PrefixObserver:
    prefix_stop_supported = True
    def __init__(self, native):
        self.native = native
        self.spec = ReadoutSpec('DM05_native_VLM_prefix',
            'actual _compute_prefix_cache returned prefix hidden states',
            'token_type_ids image positions plus verified original instruction span; state language excluded',
            'original DM05 _compute_prefix_cache and Capture.pooled token/offset identity checks',
            module_path='policy._compute_prefix_cache')

    @contextmanager
    def capture(self, item):
        self.records = []
        batch = self.native.batch(item)
        processor = None
        for transform in self.native.inference.input_transform.transforms:
            candidate = getattr(transform, 'processor', None)
            if candidate is not None and hasattr(candidate, 'tokenizer'):
                processor = candidate
        if processor is None:
            raise ReadoutUnavailable('native DM05 inference tokenization processor not found')
        original = self.native.model._compute_prefix_cache
        def observed(*args, **kwargs):
            result = original(*args, **kwargs)
            if not self.records:
                hidden = result[1]
                from native_backends.v6_12.triangle.readout import exact_task_mask
                ids = batch['input_ids']
                mask = batch['attention_mask'].bool()
                task = exact_task_mask(ids, processor.tokenizer, item['metadata']['instruction'])
                if task is None:
                    raise ReadoutUnavailable('DM05 actual instruction token span unresolved')
                image = batch['token_type_ids'].bool()
                self.records.append(masked_mean(hidden, (image | task) & mask))
                if getattr(self, 'stop_after_record', False):
                    raise SensoryPrefixComplete()
            return result
        self.native.model._compute_prefix_cache = observed
        try:
            yield self
        finally:
            self.native.model._compute_prefix_cache = original

    def value(self):
        if len(self.records) != 1:
            raise ReadoutUnavailable('actual DM05 initial perception prefix missing')
        return self.records[0]


class GigaPrefixObserver:
    def __init__(self, native):
        self.policy = native.policy
        self.norm = self.policy.paligemma_with_expert.norms[0]
        self.spec = ReadoutSpec('GigaBrain_PaliGemma2',
            'paligemma_with_expert.norms[0] output of actual initial prefix',
            'native image/instruction pad mask excluding proprio anchor and optional learned trajectory tokens',
            'giga_models/models/vla/giga_brain_0/modeling_giga_brain_0.py::embed_prefix and sample_actions',
            module_path='policy.paligemma_with_expert.norms[0]')

    @contextmanager
    def capture(self, item):
        import inspect
        self.records = []
        self.mask = None
        original = self.policy.embed_prefix
        signature = inspect.signature(original)
        def observed(*args, **kwargs):
            result = original(*args, **kwargs)
            values = signature.bind(*args, **kwargs).arguments
            ids = values['lang_tokens']
            mask = result[1].bool().clone()
            text_length = ids.shape[-1]
            image_end = mask.shape[-1] - text_length
            proprio_id = self.policy.propri_token_id
            if proprio_id is not None:
                mask[:, image_end:] &= ids != proprio_id
            trajectory_start = result[5]
            if trajectory_start is not None:
                mask[:, trajectory_start:trajectory_start+self.policy.num_traj_tokens] = False
            self.mask = mask
            return result
        def final(module, args, output):
            if self.records:
                return
            hidden = tensor_output(output)
            if self.mask is None:
                raise ReadoutUnavailable('Giga native prefix mask not observed')
            mask = self.mask
            # Original _prepend_proprio_prefix_tokens adds optional state memory
            # to the front; those positions remain genuine context, not pooled.
            extra = hidden.shape[1] - mask.shape[1]
            if extra < 0:
                raise ReadoutUnavailable('Giga actual prefix layout changed')
            if extra:
                mask = torch.nn.functional.pad(mask, (extra, 0), value=False)
            self.records.append(masked_mean(hidden, mask))
        self.policy.embed_prefix = observed
        handle = self.norm.register_forward_hook(final)
        try:
            yield self
        finally:
            self.policy.embed_prefix = original
            handle.remove()

    def value(self):
        if len(self.records) != 1:
            raise ReadoutUnavailable('actual Giga sensory norm endpoint missing')
        return self.records[0]


class PrefixNormObserver:
    """Explicit Smol/Ling native prefix mask and final VLM norm."""
    prefix_stop_supported = True
    def __init__(self, native):
        self.mid = native.mid
        self.core = native.policy.model
        if self.mid == 6:
            self.norm = self.core.vlm_with_expert.get_vlm_model().text_model.norm
            path = 'policy.model.vlm_with_expert.get_vlm_model().text_model.norm'
        elif self.mid == 31:
            self.norm = self.core.qwenvl_with_expert.qwenvl.model.language_model.norm
            path = 'policy.model.qwenvl_with_expert.qwenvl.model.language_model.norm'
        elif self.mid == 56:
            self.norm = self.core.qwenvl_with_expert.qwenvl.model.norm
            path = 'policy.model.qwenvl_with_expert.qwenvl.model.norm'
        else:
            raise ValueError(self.mid)
        self.spec = ReadoutSpec('native_embedded_visual_language_prefix',
            'actual initial VLM final norm output',
            'native image/instruction prefix pad mask; separate state and learned geometry/video queries excluded',
            'original embed_prefix return and native final VLM norm in unchanged cache prefill',
            module_path=path)

    @contextmanager
    def capture(self, item):
        import inspect
        self.records = []
        self.mask = None
        original = self.core.embed_prefix
        signature = inspect.signature(original)
        def observed(*args, **kwargs):
            result = original(*args, **kwargs)
            values = signature.bind(*args, **kwargs).arguments
            mask = result[1].bool().clone()
            if self.mid == 6:
                # Source att_masks marks the separate state tokens as 1; all
                # image/instruction positions are 0, including image delimiters.
                mask &= ~result[2].bool()
            elif self.mid == 31 and self.core.use_depth_align and self.core.align_type == 'query':
                spans_fn = original.__func__.__globals__['prefix_query_token_spans']
                spans = spans_fn(mask.shape[1], self.core.num_task_tokens, True,
                    self.core.use_future_depth,
                    use_future_video=getattr(self.core, 'use_future_video', False),
                    use_future_video_cls=getattr(self.core, 'use_future_video_cls', False),
                    use_future_video_patch=getattr(self.core, 'use_future_video_patch', True),
                    future_video_share_future_depth_query=getattr(self.core, 'future_video_share_future_depth_query', False))
                for start, end in spans.values():
                    mask[:, start:end] = False
            elif self.mid == 56 and self.core.use_depth_align and self.core.align_type == 'query':
                count = 3*self.core.num_task_tokens
                language_length = values['lang_tokens'].shape[1]
                image_length = mask.shape[1] - language_length - count
                mask[:, image_length:image_length+count] = False
            self.mask = mask
            return result
        def final(module, args, output):
            if self.records:
                return
            if self.mask is None:
                raise ReadoutUnavailable('actual native image/instruction mask missing before final norm')
            self.records.append(masked_mean(tensor_output(output), self.mask))
            if getattr(self, 'stop_after_record', False):
                raise SensoryPrefixComplete()
        self.core.embed_prefix = observed
        handle = self.norm.register_forward_hook(final)
        try:
            yield self
        finally:
            self.core.embed_prefix = original
            handle.remove()

    def value(self):
        if len(self.records) != 1:
            raise ReadoutUnavailable('actual native sensory prefix norm was not observed')
        return self.records[0]


def build(native):
    mid = int(native.mid)
    if mid in BACKBONE_IDS:
        observer = BackboneObserver(native)
    elif mid in QWEN_IDS:
        observer = QwenObserver(native)
    elif mid == 22:
        observer = RDTConditionObserver(native)
    elif mid in (8, 10, 11):
        observer = ExternalAcceptedReader(native)
    elif mid == 18:
        observer = DM05PrefixObserver(native)
    elif mid == 28:
        observer = GigaPrefixObserver(native)
    elif mid in (6, 31, 56):
        observer = PrefixNormObserver(native)
    elif mid == 50:
        from .s2_readout_hy import build as build_hy
        return build_hy(native)
    else:
        raise ReadoutUnavailable("Outside the simulation registry")
    return observer, observer.spec
