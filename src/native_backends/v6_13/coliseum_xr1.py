"""XR1 base with the RoboColiseum instruction input profile."""
from contextlib import contextmanager
import json
from types import SimpleNamespace

import torch

from . import ROOT


class Native:
    def __init__(self, mid=16, bench="robocoliseum", board="instruction"):
        if (mid, bench, board) != (16, "robocoliseum", "instruction"):
            raise ValueError("XR1 G2 entry requires the instruction profile")
        from .core import bootstrap
        bootstrap()
        from native_backends.v6_12.generation_target import xr1

        self.profile = next(
            p for p in json.loads((ROOT / "manifest/coliseum_additional_profiles.json").read_text())["profiles"]
            if p["model_id"] == mid and p["board"] == board
        )
        if self.profile["status"] != "official_submission_instruction_profile_complete":
            raise ValueError("XR1 instruction profile is not ready")
        self.module = xr1
        self.model, self.stats, self.identity = xr1.load(fixed_config=ROOT/self.profile["config"])
        self.model.bfloat16().eval().requires_grad_(False)
        self.processor = xr1.processor()
        self.capture = xr1.Capture(self.model)
        self.hidden = self.capture
        self.reader = SimpleNamespace(records={})
        self.mid = mid
        self.bench = bench
        self.board = board
        self.model_id = mid
        self.mode = self.action_mode = "ee"
        self.checkpoint = str(xr1.WEIGHTS)
        self.init_path = xr1.WEIGHTS
        self.init_scope = "action_pretrained_base: released XR1 original network and native action expert; zero G2 target parameter loading"
        self.effective = list(self.profile["official_action_mask_indices"])
        self.order = torch.tensor(self.profile["raw_to_native_state_order"], device="cuda", dtype=torch.long)
        if self.stats["mean"].shape != (30, 60) or self.stats["std"].shape != (30, 60):
            raise ValueError("XR1 instruction action statistics require thirty by sixty")
        if self.stats["q01"].shape != (1, 60) or self.stats["q99"].shape != (1, 60):
            raise ValueError("XR1 instruction state quantiles require one by sixty")
        if tuple(self.model.action_shape) != (30, 60) or tuple(self.model.state_shape) != (1, 60):
            raise ValueError("XR1 state/action shape differs from G2 profile")
        self.native_math_flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        self.identity.update(
            benchmark=bench, board=board, fixed_statistics_source=self.profile["config"],
            effective_channels=self.effective, native_horizon=30, native_channels=60,
            statistics_fit_on_current_holdout=False, input_profile=self.profile,
        )
        self.initialization = dict(self.identity, init_scope=self.init_scope)
        self.contract = dict(
            self.identity, model_id=mid, init_scope=self.init_scope,
            base_stage="action_pretrained_base", native_action_channels=60,
            padding_channels=[i for i in range(60) if i not in self.effective],
            NFE=int(self.model.num_steps), H_width=1024,
            H_width_source="released native XR1 action_output_layer input; original 1024-dimensional DiT residual",
            H_module="action_output_layer input", H_position="original DiT residual after native time conditioning",
            prediction_type="forward_time_flow_derivative", U_formula="x+(1-t)*Y",
            normalization="published instruction state quantile after pad60, clip[-1,1]; native per-timestep action mean/std",
            physical_action_contract="current arm_base_link EE-local xyz/rotation-vector deltas and gripper deltas; G2 quaternion frame unchanged",
            original_action_mask=self.effective,
            constant_training_action_indices=self.profile["constant_training_action_indices"],
            native_matmul_TF32=self.native_math_flags[0], native_cudnn_TF32=self.native_math_flags[1], geometry_TF32=False,
            input_profile_revision=self.profile["profile_revision"],
            execution_scope="existing fixed BF16 network and full original solver; no optimizer/distributed wrapper",
            image_processing="existing CUDA keep-aspect bicubic XR1 resize, factor32 max160000 pixels; official camera order and prompt",
            last_native_output_identity="actual native generated normalized action30x60",
        )
        self.adapter = self

    @property
    def policy(self):
        return self.model

    def reset(self):
        raise RuntimeError("fixed pretrained parameters; use runtime-state restoration")

    def encoded_state(self, item):
        raw = item["states"]["joint"].to(device="cuda", dtype=torch.float32)
        if raw.numel() != 16:
            raise ValueError("G2 instruction requires fourteen recorded joints and two grippers")
        state = torch.zeros((1, 60), device=raw.device, dtype=torch.float32)
        state[0, :16] = raw.index_select(-1, self.order)
        valid = self.stats["q99"] > self.stats["q01"]
        out = torch.zeros_like(state)
        out[valid] = 2.0 * (state[valid] - self.stats["q01"][valid]) / (
            self.stats["q99"][valid] - self.stats["q01"][valid] + 1e-6
        ) - 1.0
        return out.clamp(-1.0, 1.0)[None]

    def make_batch(self, item):
        if item["metadata"].get("board") != self.board:
            raise ValueError("G2 observation board differs from XR1 frozen profile")
        images = [self.module.resize(item["decoded_images"][name], "cuda:0")
                  for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")]
        # The dedicated submission server uses the actual prompt unchanged.
        instruction = item["metadata"]["instruction"]
        value = self.processor.apply_chat_template(
            [self.module.messages(instruction, images)], tokenize=True, return_dict=True,
            return_tensors="pt", padding=True, images_kwargs={"do_resize": False, "device": "cuda:0"},
        )
        batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in dict(value).items()}
        mask = torch.zeros((1, 30, 60), device="cuda", dtype=torch.bool)
        mask[:, :, self.effective] = True
        batch.update(state=self.encoded_state(item), action=torch.zeros((1, 30, 60), device="cuda", dtype=torch.bfloat16), action_mask=mask)
        return batch

    @contextmanager
    def prefix_only(self):
        def record(module, args, value):
            self.capture.Z = value.detach().clone()
        hook = self.model.vlm.model.language_model.norm.register_forward_hook(record)
        try:
            yield
        finally:
            hook.remove()

    def pooled(self, batch, item):
        from native_backends.v6_12.supplement.readout import pool
        ids = batch["input_ids"]
        mask = batch["attention_mask"].bool()
        rendered = self.processor.tokenizer.decode(ids[0], skip_special_tokens=False)
        encoded = self.processor.tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
        if encoded["input_ids"] != ids[0].tolist():
            raise RuntimeError("XR1 official instruction token identity differs after rendering")
        task = item["metadata"]["instruction"]
        start = rendered.find(task)
        if start < 0:
            raise RuntimeError("XR1 exact official instruction span missing")
        task_mask = torch.tensor(
            [[end > start and begin < start + len(task) and end > begin
              for begin, end in encoded["offset_mapping"]]], device=ids.device,
        ) & mask
        return {
            "native_prefix": pool(self.capture.Z, mask)[0],
            "image_task_span": pool(self.capture.Z, (ids == 151655) | task_mask)[0],
        }

    def run(self, item, seed, capture=True):
        self.last_native_output = None
        self.reader.records = {}
        self.capture.Z = None
        batch = self.make_batch(item)
        flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = self.native_math_flags
        try:
            with torch.random.fork_rng(devices=[0]), torch.no_grad():
                torch.manual_seed(int(seed))
                torch.cuda.manual_seed_all(int(seed))
                try:
                    with self.capture.capture() if capture else self.prefix_only():
                        native = self.model.generate(dict(batch))
                finally:
                    # Also retain actual observation readouts when the root runner
                    # exits at a completed native NFE through PrefixComplete.
                    if self.capture.Z is not None:
                        z = self.pooled(batch, item)
                        self.reader.records = {("P3-VT", k): (v[None], {}) for k, v in z.items()}
            self.last_native_output = native.detach().clone()
            if not capture:
                return None, z, [], []
            nodes = list(self.capture.nodes)
            if len(nodes) != int(self.model.num_steps):
                raise RuntimeError("XR1 complete native solver did not expose every original NFE")
            if any(n["H"].shape[-1] != 1024 for n in nodes):
                raise RuntimeError("XR1 actual action residual width differs from frozen native constructor")
            return None, z, nodes, [nodes[0]["x"].detach().clone()]
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
