"""Observation-only sensory readouts for S²."""
from contextlib import contextmanager
from dataclasses import dataclass, asdict
import torch
from .s2_readout_api import SensoryPrefixComplete


class ReadoutUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class ReadoutSpec:
    family: str
    position: str
    mask: str
    source: str
    kind: str = 'VLA'
    module_path: str | None = None
    block_index: int | None = None


READER_IDS = frozenset((1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                        17, 18, 19, 21, 22, 24, 25))
# Per-model sensory endpoints (independent encoders are marked separately).
READER_SPECS = {
    mid: ReadoutSpec('accepted_native_VLA_reader', 'P3-VT',
                    'image_task_span',
                    'v6_12/triangle/runtime.py::tap and its explicit family reader')
    for mid in READER_IDS
}
for _mid in (2, 3, 4, 5, 9, 16, 19, 21, 25):
    READER_SPECS[_mid] = ReadoutSpec(
        'accepted_native_VLA_reader', 'P3-VT', 'native_prefix',
        'v6_12/triangle/runtime.py::tap; actual nonpadding image/instruction prefix '
        'including native prompt/BOS/chat tokens; separate action/state stream excluded')
for _mid in (22, 24):
    READER_SPECS[_mid] = ReadoutSpec(
        'separate_visual_text_encoders_native_condition_adaptors',
        'native_observation_condition', 'image_task_span',
        'v6_12/generation_target/rdt.py::Reader or hrdt.py::Reader; '
        'actual image and language condition tensors, without state tokens')


def resolve(root, path):
    value = root
    for part in path.split('.'):
        if part.isdigit():
            value = value[int(part)]
        else:
            value = getattr(value, part)
    return value


def masked_mean(hidden, mask):
    if hidden.ndim != 3 or mask.shape != hidden.shape[:2]:
        raise ValueError(('sensory token/mask shape', tuple(hidden.shape), tuple(mask.shape)))
    if not hidden.is_cuda or not mask.is_cuda:
        raise ValueError('formal sensory reduction requires native CUDA tensors')
    mask = mask.bool()
    count = mask.sum(-1)
    z = (hidden.detach().float() * mask[..., None]).sum(-2) / count.clamp_min(1)[..., None]
    norms = z.norm(dim=-1)
    valid = (count > 0) & (norms > 0) & torch.isfinite(z).all(-1)
    if not bool(valid.all()):
        raise ReadoutUnavailable('empty, zero, or nonfinite actual sensory representation')
    return z, dict(token_count=count, pre_L2_norm=norms, valid=valid)


def tensor_output(value):
    if isinstance(value, torch.Tensor):
        return value
    if hasattr(value, 'last_hidden_state'):
        return value.last_hidden_state
    if isinstance(value, dict):
        for key in ('backbone_features', 'last_hidden_state', 'hidden_states'):
            result = value.get(key)
            if isinstance(result, torch.Tensor):
                return result
            if key == 'hidden_states' and isinstance(result, (tuple, list)):
                return result[-1]
    if isinstance(value, (tuple, list)) and value and isinstance(value[0], torch.Tensor):
        return value[0]
    raise ReadoutUnavailable('the declared sensory module returned no token tensor')


def _metadata_value(value):
    if isinstance(value, torch.Tensor):
        if value.numel() > 16:
            return dict(shape=list(value.shape), dtype=str(value.dtype))
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {k: _metadata_value(v) for k, v in value.items()}
    return value


class S2Readout:
    """Per-model sensory endpoint.

    ``capture(item, seed)`` returns ``Z[D]`` and small diagnostics. It uses the
    existing native complete inference route. ``observe`` is also exposed for
    a caller that already owns the native invocation and wants to share it.
    """
    def __init__(self, native):
        self.native = native
        self.mid = int(getattr(native, 'mid', native.contract.get('model_id')))
        self.bench = getattr(native, 'bench', native.contract.get('benchmark'))
        self._strategy = None
        self._current = None
        # Initialize return-only collectors used by inherited wrappers during plain inference.
        collectors = getattr(native, 'hidden', getattr(native, 'capture', None))
        if collectors is not None:
            for name in ('nodes', 'noises'):
                if not hasattr(collectors, name):
                    setattr(collectors, name, [])
        if self.mid in READER_SPECS and (hasattr(native, 'reader') or hasattr(native, 'prefix_only')):
            self.spec = READER_SPECS[self.mid]
            self._strategy = 'accepted_reader'
        else:
            from .s2_readout_torch import build
            self._observer, self.spec = build(native)
            self._strategy = 'native_observer'
        self.contract = dict(
            model_id=self.mid, benchmark=self.bench,
            readout_revision='v6-13-add.s2-sensory-readout.1',
            **asdict(self.spec),
            reduction='FP32 masked arithmetic mean of actual native tokens; cosine normalization only in Gram builder',
            native_precision='unchanged; source native contract retained separately',
            original_preprocessing=True, original_image_views=True,
            original_legal_history=True, future_reference_fed_to_model=False,
            action_H_substitution=False, feature_persistence='bounded live CUDA/RAM only',
            h=7, k=10,
            native_contract=dict(native.contract))
        self.contract['semantic_variant'] = (
            'architecture_specific_native_visual_language_conditions_no_joint_VLM_P3'
            if self.mid in (22, 24) else 'native_P3_image_instruction')

    def _reader_value(self, result):
        reader = getattr(self.native, 'reader', None)
        records = getattr(reader, 'records', {})
        key = (self.spec.position, self.spec.mask)
        if key in records:
            z, diag = records[key]
            return z, diag
        # XR/DM fixed inference returns the same independently masked true
        # VLM prefix through the documented run result, without a Reader object.
        if self.mid in READER_IDS and isinstance(result, (tuple, list)):
            values = result[1]
            if isinstance(values, dict) and self.spec.mask in values:
                z = values[self.spec.mask]
                if z.ndim == 1:
                    z = z[None]
                return z, dict(token_count=None, pre_L2_norm=z.float().norm(dim=-1),
                               valid=torch.isfinite(z).all(-1),
                               mask_witness='declared native sensory reader run-result mapping')
        raise ReadoutUnavailable(f'm{self.mid}: exact genuine P3-VT/{self.spec.mask} missing; no fallback')

    @contextmanager
    def observe(self, item):
        self._current = None
        if self._strategy == 'native_observer':
            with self._observer.capture(item):
                yield self
            self._current = self._observer.value()
        else:
            yield self

    @torch.no_grad()
    def capture(self, item, seed, *, truncate=False):
        if truncate and not self.supports_prefix_stop:
            raise ValueError('this exact native sensory mapper has no verified prefix stop')
        result = None
        if self._strategy == 'native_observer':
            self._observer.stop_after_record = bool(truncate)
        try:
            with self.observe(item):
                if self.independent_perceptual_forward:
                    self._observer.extract(item, int(seed))
                else:
                    result = self.native.run(item, int(seed), capture=False)
        except SensoryPrefixComplete:
            if not truncate:
                raise
            self._current = self._observer.value()
        finally:
            if self._strategy == 'native_observer':
                self._observer.stop_after_record = False
        if self._strategy == 'accepted_reader':
            self._current = self._reader_value(result)
        z, diagnostics = self._current
        if self.mid == 16 and z.ndim == 3 and tuple(z.shape[:2]) == (1, 1):
            # Remove the singleton record axis added by XR1's scalar-record mapper.
            z = z.squeeze(1)
            diagnostics = dict(diagnostics, native_pooled_record_singleton_removed=True)
        if z.ndim != 2 or z.shape[0] != 1:
            raise ReadoutUnavailable(('native sensory batch must remain one actual O', tuple(z.shape)))
        z = z[0].detach().float()
        if not z.is_cuda or not bool(torch.isfinite(z).all()) or not bool(z.norm() > 0):
            raise ReadoutUnavailable('actual sensory Z is not a valid nonzero CUDA vector')
        auxiliary = getattr(self._observer, 'auxiliary_values', {}) if self._strategy == 'native_observer' else {}
        return dict(Z=z, diagnostics=_metadata_value(diagnostics),
                    contract=self.contract, native_result=result,
                    auxiliary_Z={key:value[0].detach().float() for key,value in auxiliary.items()})

    def close(self):
        self._current = None


def make_readout(native, **kwargs):
    return S2Readout(native, **kwargs)
