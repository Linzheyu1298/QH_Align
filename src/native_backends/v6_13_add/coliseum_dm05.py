from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""Original non-MEM DM05 G2 inputs with source-faithful rebuilt statistics."""
from contextlib import nullcontext
import importlib
import json
import os
from pathlib import Path
import sys
import torch
from . import ROOT, TMP_ROOT, REVISION

OLD = Path(str(_assets/'coliseum'))
SOURCE_REVISION = 'fe1ed79a22d81cc1bfbeb2b4418bbb79fc75fc50'
WEIGHT_REVISION = '5cd18734814abb075a9ccfd9ad6d16777b5cf10e'


class RunningStats:
    """CUDA port of the publisher's adaptive 5,000-bin RunningStats.

    Mean moments follow the input FP32 dtype. Histogram edges and weighted
    counts retain the publisher's FP64 representation and update order.
    """
    def __init__(self):
        self.count = 0
        self.bins = 5000

    def histogram(self, values, edges, weights=None):
        values = values.double().contiguous()
        # NumPy histogram includes the final edge in its last interval.
        locations = torch.searchsorted(edges, values, right=True) - 1
        locations = torch.where(values == edges[-1], self.bins - 1, locations)
        valid = (locations >= 0) & (locations < self.bins)
        result = torch.zeros(self.bins, device=values.device, dtype=torch.float64)
        result.scatter_add_(0, locations[valid], (weights[valid] if weights is not None else torch.ones_like(values[valid])))
        return result

    def update(self, values):
        if values.ndim != 2 or not values.shape[0]:
            raise ValueError('nonempty rows by native channels required')
        n, width = values.shape
        if self.count == 0:
            self.mean = values.mean(0)
            self.squares = values.square().mean(0)
            self.low, self.high = values.amin(0), values.amax(0)
            self.hist = torch.zeros((width, self.bins), device=values.device, dtype=torch.float64)
            self.edges = torch.stack([torch.linspace(float(self.low[i])-1e-10, float(self.high[i])+1e-10, self.bins+1, device=values.device, dtype=torch.float64) for i in range(width)])
        else:
            new_low, new_high = values.amin(0), values.amax(0)
            changed = bool((new_low < self.low).any() | (new_high > self.high).any())
            self.low, self.high = torch.minimum(self.low, new_low), torch.maximum(self.high, new_high)
            if changed:
                for i in range(width):
                    edges = torch.linspace(float(self.low[i]), float(self.high[i]), self.bins+1, device=values.device, dtype=torch.float64)
                    self.hist[i] = self.histogram(self.edges[i, :-1], edges, self.hist[i])
                    self.edges[i] = edges
        self.count += n
        self.mean += (values.mean(0)-self.mean) * (n/self.count)
        self.squares += (values.square().mean(0)-self.squares) * (n/self.count)
        for i in range(width):
            self.hist[i] += self.histogram(values[:, i], self.edges[i])

    def result(self):
        if self.count < 2:
            raise ValueError('at least two native vectors required')
        cumulative = self.hist.cumsum(-1)
        qs = []
        for q in (.01, .99):
            indices = torch.searchsorted(cumulative.contiguous(), torch.full((cumulative.shape[0], 1), q*self.count, device=cumulative.device, dtype=torch.float64)).squeeze(1)
            qs.append(self.edges.gather(1, indices[:, None]).squeeze(1))
        # Official DM05DataConfig.compute_norm_stats strips min/max.
        return dict(mean=self.mean.tolist(), std=(self.squares-self.mean.square()).clamp_min(0).sqrt().tolist(), q01=qs[0].tolist(), q99=qs[1].tolist())


def norm_path(board):
    return TMP_ROOT / 'coliseum_dm05_norm' / ('instruction' if board == 'robust' else board) / 'norm_stats.json'


class Native:
    def __init__(self, mid=18, bench='robocoliseum', board='instruction'):
        if mid != 18 or bench != 'robocoliseum' or board not in ('instruction', 'manip', 'spatial', 'robust'):
            raise ValueError('non-MEM DM05 G2 source entry required')
        from native_backends.v6_12.generation_target import dm05
        self.module, self.mid, self.bench, self.board = dm05, mid, bench, board
        sys.path.insert(0, str(OLD / 'runtime/g2_deps'))
        os.environ['NO_ALBUMENTATIONS_UPDATE'] = '1'
        dm05.imports()
        entry = 'playground.dm05_robocoliseum_manipulation' if board == 'manip' else 'playground.dm05_robocoliseum'
        published = importlib.import_module(entry)
        path = norm_path(board)
        document = json.loads(path.read_text())
        if document.get('algorithm') != 'official_RunningStats_5000_dynamic_bins_shuffle128' or not document.get('source_episode_disjoint_from_B0_B1'):
            raise ValueError('independent normalization metadata required')
        self.model, self.stats, source = dm05.load(mid, stats_override=path)
        self.model.float()
        self.model.set_precision_policy('fp32_mixed')
        self.model.eval().requires_grad_(False)
        self.horizon = 30 if board == 'manip' else 50
        self.model.config.chunk_size = self.horizon
        self.model.model.config.chunk_size = self.horizon
        self.model._can_use_suffix_graph = lambda *args, **kwargs: False
        self.inference = published.DM05InferenceConfig()
        self.inference._initialize(model=self.model, model_name_or_path=source['source_checkpoint'], norm_stats_path=str(path), n_bins=256, model_max_length=4096 if board == 'manip' else 1536, use_absolute_action=True, add_state=True, is_history=False)
        self.hidden = dm05.Capture(self.model)
        self.capture = self.hidden
        self.policy = self.model
        self.adapter = self
        self.init_path = Path(source['source_checkpoint'])
        self.checkpoint = str(self.init_path)
        self.init_scope = 'action_pretrained_base: DM05 with G2 codec and 5000-bin normalization'
        weights_file = self.init_path/'model.safetensors'
        self.initialization = dict(source_checkpoint=self.checkpoint, source_loading=source['source_loading'], weight_repo='Dexmal/DM05', weight_revision=WEIGHT_REVISION, weight_file=str(weights_file), weight_bytes=weights_file.stat().st_size, weight_mtime=weights_file.stat().st_mtime, native_source=str(dm05.CODE), code_revision=SOURCE_REVISION, normalization_source=str(path), normalization_receipt=str(ROOT / 'manifest' / f'coliseum_dm05_norm_{board if board != "robust" else "instruction"}.json'), target_weights_loaded=False, precision='published G2 fp32_mixed')
        effective = [0,1,2,3,4,5,20,6,7,8,9,10,11,12,21,13] + ([14] if board == 'manip' else [])
        self.contract = dict(model_id=mid, benchmark=bench, board=board, base_stage='action_pretrained_base', native_horizon=self.horizon, NFE=10, native_action_channels=32, effective_channels=effective, padding_channels=[i for i in range(32) if i not in effective], H_width=self.model.model.action_in_proj.out_features, H_module='_action_output_proj input', H_position='original final action representation before native output projection', prediction_type='reverse_time_flow_derivative', U_formula='x-t*Y', source_revision='Dexmal/DM05; existing exact loaded file receipt', code_revision=SOURCE_REVISION, adapter_revision=REVISION, state_action_stats_source=str(path), normalization='5000-bin dynamic RunningStats on source episodes (shuffle 128; mean/std/quantiles)', normalization_original_published=False, normalization_reconstructed=True, normalization_algorithm=document['algorithm'], norm_source=document['norm_source'], native_input_entrypoint=entry, camera_order=['Head','Left wrist','Right wrist'], state_shared_width=22, input_identity_verified=True, native_Q_contract='original complete horizon by32 random action; native action mask first22; score actual16/17 G2 slots', last_native_output_identity='complete native normalized horizon by32', precision='published G2 FP32 weights/projections with BF16 inference context', manipulation_gripper_sign_flip=board=='manip', normalization_clip_to_bounds=self.inference.clip_to_bounds, action_protocol='relative joint commands and absolute grippers; manipulation waist is shared14')
        self.contract.update(source_revision=WEIGHT_REVISION, weight_repository='Dexmal/DM05')
        self._prepared = {}

    def batch(self, item):
        metadata = item['metadata']
        key = metadata['observation_id']
        if key in self._prepared:
            return self._prepared[key]
        from PIL import Image
        images = []
        for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            value = item['decoded_images'][name].permute(1,2,0).contiguous().cpu()
            # NumPy view is used only as PIL's byte-serialization boundary;
            # image and tensor arithmetic remain in the native/Torch paths.
            images.append(Image.frombytes('RGB', (value.shape[1], value.shape[0]), value.numpy().tobytes()))
        raw = item['states']['joint'].float().cuda()
        order = list(range(7)) + [14] + list(range(7,14)) + [15] + (list(range(16,21)) if self.board=='manip' else [])
        native = raw[torch.tensor(order, device=raw.device)]
        request = self.inference._prepare_model_input(images=images, states=native.tolist(), text=metadata['instruction'], robot_type='Agibot G2')
        batch = self.inference.input_transform(request)
        mask = torch.zeros((1,1,32), device='cuda', dtype=self.model.model.action_in_proj.weight.dtype)
        mask[...,:22] = 1
        value = {k:batch[k] for k in ('input_ids','attention_mask','pixel_values','token_type_ids')}
        value.update(diffusion_steps=10, action_mask=mask, history_pixel_values=batch.get('history_pixel_values'), history_mask=batch.get('history_mask'))
        self._prepared[key] = value
        return value

    def run(self, item, seed, capture=True):
        from opendm.exp.dm05_exp import dm05_inference_context
        batch = self.batch(item)
        with torch.random.fork_rng(devices=[0]), torch.no_grad():
            torch.manual_seed(int(seed))
            torch.cuda.manual_seed_all(int(seed))
            with self.hidden.capture() if capture else nullcontext():
                with dm05_inference_context(self.inference.device, self.model.precision_policy):
                    result = self.model.inference_action(**batch)
        return result, {}, list(self.hidden.nodes) if capture else [], list(self.hidden.noises) if capture else []
