"""Public simulation capture and scoring. Inspecting the schedule needs only Python."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
import os
import sys
from pathlib import Path
from statistics import mean

from historical_settings import S2_NEIGHBORS, capture_grids, model_grids, model_settings


def _parse(kind):
    parser = argparse.ArgumentParser(description=f"Capture or score {kind} simulation panels")
    parser.add_argument("--benchmark", required=True, choices=("robodojo", "robotwin", "robocasa365", "robocoliseum"))
    parser.add_argument("--board", choices=("instruction", "manip", "spatial", "robust"))
    parser.add_argument("--model-id", type=int)
    parser.add_argument("--panel", choices=("B0", "B1", "both"), default="both")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--gpu", type=int, help="Index within the visible CUDA devices")
    parser.add_argument("--list-queries", action="store_true")
    parser.add_argument("--inspect-settings", action="store_true")
    if kind == "qh":
        parser.add_argument("--mode", default="first_step", choices=("first_step", "five_call", "inspect"))
        parser.add_argument("--grid", type=int)
        parser.add_argument("--latin-seed", type=int)
        parser.add_argument("--qh-tensors", type=Path, dest="cache")
    else:
        parser.add_argument("--k", type=int, default=S2_NEIGHBORS)
        parser.add_argument("--features-pt", type=Path, dest="cache")
        parser.set_defaults(grid=None, mode="s2", latin_seed=None)
    args = parser.parse_args()
    if not args.model_id and not args.list_queries:
        parser.error("--model-id is required for capture and settings inspection")
    if args.cache and args.panel == "both":
        parser.error("Specify the panel of the input file with --panel B0 or --panel B1")
    if (args.benchmark == "robocoliseum") != bool(args.board):
        parser.error("Use --board only and always with robocoliseum")
    if args.gpu is not None:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        devices = visible.split(",") if visible is not None else None
        if args.gpu < 0 or devices is not None and args.gpu >= len(devices):
            parser.error("Invalid visible GPU index")
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[args.gpu] if devices else str(args.gpu)
    elif os.environ.get("CUDA_VISIBLE_DEVICES"):
        os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"].split(",")[0]
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    return args


def _plan(a, kind):
    windows = {}
    for panel in (("B0", "B1") if a.panel == "both" else (a.panel,)):
        if kind == "s2":
            reference = ("instruction" if a.board == "robust" else a.board)
            if a.model_id:
                reference = model_settings(a.model_id, a.benchmark, a.board)["identity"]["s2_reference_board"]
            grids = capture_grids(a.benchmark, reference, panel)
        elif a.model_id:
            grids = model_grids(a.model_id, a.benchmark, a.board, panel)
        else:
            grids = capture_grids(a.benchmark, a.board, panel)
        if a.grid is not None:
            grids = [g for g in grids if g["grid_index"] == a.grid]
        if not grids or any(a.latin_seed not in (None, g["latin_seed"]) for g in grids):
            raise ValueError("Grid or Latin seed does not match the selected panel")
        if kind == "qh" and a.cache and len(grids) != 1:
            raise ValueError("Use --grid to select the grid in the cached file")
        windows[panel] = grids
    return windows


def _model(settings):
    import torch
    from native_backends.v6_13.core import bootstrap

    from paths import OVERLAYS_ROOT
    from native_backends.layout import ROOT
    from native_backends.reset import FullReset

    bootstrap()
    if not torch.cuda.is_available():
        raise RuntimeError("Native capture requires one CUDA GPU")
    ident = settings["identity"]
    cfg = settings["native_contract"]["native_settings"]
    mid = ident["model_id"]
    if ident.get("overlay"):
        sys.path.insert(0, str(OVERLAYS_ROOT / ident["overlay"]))
    if mid == 6:
        sys.path[:0] = [str(OVERLAYS_ROOT / "xvla_py312_overlay"), str(ROOT / "repos/lerobot/src")]
    if mid in (1, 4):
        os.environ["JAX_PLATFORMS"] = "cpu"
        sys.path.insert(0, str(ROOT / "pi05/openpi/src"))
    if mid in (22, 24):
        # Both public diffusion policies import their own top-level models package.
        import models
        policy = "RDT_1B/rdt" if mid == 22 else "H_RDT/H_RDT"
        models.__path__.append(str(ROOT / "generation/code/XPolicyLab/policy" / policy / "models"))
    torch.manual_seed(2026)
    torch.cuda.set_device(0)
    flags = (cfg.get("native_matmul_TF32", False), cfg.get("native_cudnn_TF32", True))
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
    name, factory = ident["native_factory"].split(":")
    kwargs = {"board": ident["board"]} if ident.get("board") else {}
    native = getattr(import_module(name), factory)(ident["model_id"], ident["benchmark"], **kwargs)
    for owner in (native, getattr(native, "adapter", None)):
        for key in ("policy", "model"):
            model = getattr(owner, key, None)
            if isinstance(model, torch.nn.Module):
                model.eval()
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = flags
    if hasattr(native, "native_math_flags"):
        native.native_math_flags = flags
    native.capture_reset = FullReset(getattr(native, "adapter", native))
    return native


def _binding(ident, grids, kind):
    return dict(kind=kind, capture_id=ident["capture_id"], revision=ident["revision"],
                panel=grids[0]["panel_id"], grid_indices=[g["grid_index"] for g in grids],
                observation_ids=[r["observation_id"] for g in grids for r in g["observations"]],
                noise_seeds=[list(g["noise_seeds"]) for g in grids] if kind == "qh" else [],
                latin=[[g["pi_O"], g["pi_Q"]] for g in grids] if kind == "qh" else [])


def _load(path, binding):
    import torch

    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if "binding" in bundle and bundle["binding"] != binding:
        raise ValueError("Cached file belongs to a different capture")
    if "binding" not in bundle:
        # Tensor files without embedded metadata rely on caller-supplied flags.
        for key in ("capture_id", "panel", "observation_ids", "revision"):
            if key in bundle and bundle[key] != binding[key]:
                raise ValueError(f"Cached {key} differs from the requested configuration")
        print("Input tensor file has no metadata; using requested model, panel, and observation order.", file=sys.stderr)
    return bundle


def _save(path, data):
    import torch

    if hasattr(torch.serialization, "set_crc32_options"):
        torch.serialization.set_crc32_options(False)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(data, temp)
    temp.replace(path)


def _qh(native, cfg, grid, calls, component):
    import torch
    from benchmarks.native_inputs import observation
    from models.hook_runner import slice_q_scored_view

    captured = getattr(native, "hidden", None) or native.capture
    bank, values = [], {n: [] for n in calls}
    with torch.no_grad():
        for i, row in enumerate(grid["observations"]):
            item, _ = observation(row, cfg.model_id)
            for j, seed in enumerate(grid["noise_seeds"]):
                native.capture_reset.restore_runtime()
                native.run(item, seed, capture=True)
                nodes = captured.nodes
                if len(nodes) != cfg.nfe:
                    raise ValueError(f"Expected {cfg.nfe} native calls, saw {len(nodes)}")
                raw = getattr(captured, "noises", None) or [nodes[0]["x"]]
                if not i:
                    bank.append(tuple(q.detach().clone() for q in raw))
                elif len(bank[j]) != len(raw) or any(not torch.equal(x, y) for x, y in zip(bank[j], raw)):
                    raise ValueError(f"Native noise varied across observations for seed {seed}")
                for call in values:
                    h = nodes[call-1]["H"]
                    if h.ndim == 3 and h.size(0) == 1:
                        h = h[0]
                    if h.ndim != 2 or h[:4].shape != (4, cfg.hidden_width):
                        raise ValueError(f"Invalid native readout at call {call}, shape {tuple(h.shape)}")
                    values[call].append(h[:4].detach().float().clone())
    q = torch.stack([slice_q_scored_view(parts[component], cfg) for parts in bank]).float()
    hidden = {n: torch.stack(v).view(16, 16, 4, cfg.hidden_width).cpu() for n, v in values.items()}
    return dict(Q=q.cpu(), H=hidden[1], H_by_call=hidden,
                native_noise=[[x.cpu() for x in parts] for parts in bank])


def _qh_score(bundle, cfg, grid, calls, device):
    from alignment.qh_align import score_grid

    q = bundle["Q"].to(device)
    if q.shape != (16, 4, cfg.scored_channels):
        raise ValueError("Q shape differs from the native channel map")
    scores = {}
    for call in dict.fromkeys(calls):
        h = bundle.get("H_by_call", {1: bundle["H"]})[call].to(device)
        if h.shape != (16, 16, 4, cfg.hidden_width):
            raise ValueError("H shape differs from the native readout")
        rows, _, _ = score_grid(q, h, seed=grid["latin_seed"],
                                latin_permutations={k: grid[k] for k in ("pi_O", "pi_Q")})
        blocks = [x["value"] for x in rows if x["protocol"] == "mixed_observation"
                  and x["metric"] == "ordinary_full_CKA"]
        if len(blocks) != 16 or None in blocks:
            raise ValueError("Incomplete mixed-observation grid")
        scores[call] = mean(blocks)
    return scores


def _sensory(native, ident, grids):
    import torch
    from benchmarks.native_inputs import observation
    from native_backends.v6_13_add.s2_readout import S2Readout

    reader = S2Readout(native)
    z, motor, seeds = [], [], []
    try:
        with torch.no_grad():
            for g in grids:
                base = ident["s2_seed_base"] + ident["s2_seed_stride"]*g["grid_index"]
                for i, row in enumerate(g["observations"]):
                    item, ref = observation(row, ident["model_id"], motor=True)
                    seeds.append(base+i)
                    native.capture_reset.restore_runtime()
                    z.append(reader.capture(item, seeds[-1])["Z"].clone())
                    motor.append(ref)
    finally:
        reader.close()
    return dict(sensory_Z=torch.stack(z).cpu(), sensory_seeds=seeds,
                **{"ee_"+key: torch.stack([x[key] for x in motor]).cpu() for key in motor[0]})


def _s2_score(bundle, n, k, device):
    from baselines.s2_metric import cosine_gram, compute_ee_dtw, compute_s2_score

    z = bundle["sensory_Z"].to(device)
    if z.ndim != 2 or z.size(0) != n or not 0 < k < n:
        raise ValueError("Expected one sensory vector per observation and 0 < k < N")
    if "motor_distances" in bundle:
        distances = bundle["motor_distances"].to(device)
    else:
        states = [bundle["ee_"+key].to(device) for key in ("position", "rotation", "gripper")]
        if states[0].shape[:2] != (n, 7):
            raise ValueError("Expected seven future states per window")
        distances = compute_ee_dtw(*states)
    if distances.shape != (n, n):
        raise ValueError("Motor distances and sensory observations must have the same order and size")
    result = compute_s2_score(cosine_gram(z), distances, k=k)
    if not result["valid"]:
        raise ValueError("Degenerate sensory or motor kernel")
    return result


def main(kind):
    a = _parse(kind)
    plan = _plan(a, kind)
    settings = model_settings(a.model_id, a.benchmark, a.board) if a.model_id else None
    if a.list_queries or a.inspect_settings or a.mode == "inspect":
        print(json.dumps(dict(model=settings, panels=plan), indent=2))
        return

    import torch
    from paths import OUTPUT_ROOT, default_device
    from models.registry import ModelRegistry

    cfg = ModelRegistry().get(a.model_id, a.benchmark, a.board)
    ident = settings["identity"]
    calls = ident["actual_calls"] if a.mode == "five_call" else [1]
    component = settings["native_contract"]["native_settings"].get("action_Q_component_index", 0)
    native = None if a.cache else _model(settings)
    device = default_device()
    root = (a.output_dir or OUTPUT_ROOT) / kind / ident["capture_id"]
    root.mkdir(parents=True, exist_ok=True)
    result = {}
    for panel, grids in plan.items():
        if kind == "qh":
            scores = []
            for grid in grids:
                binding = _binding(ident, [grid], kind)
                if a.cache:
                    bundle = _load(a.cache, binding)
                else:
                    bundle = dict(binding=binding, **_qh(native, cfg, grid, calls, component))
                    _save(root / f"{panel}_g{grid['grid_index']:02d}_{a.mode}.pt", bundle)
                scores.append(_qh_score(bundle, cfg, grid, calls, device))
            result[panel] = dict(grids=scores, by_call={c: mean(s[c] for s in scores) for c in calls})
            result[panel]["value"] = result[panel]["by_call"][1]
        else:
            binding = _binding(ident, grids, kind)
            if a.cache:
                bundle = _load(a.cache, binding)
            else:
                bundle = dict(binding=binding, **_sensory(native, ident, grids))
                _save(root / f"{panel}_features.pt", bundle)
            result[panel] = _s2_score(bundle, len(binding["observation_ids"]), a.k, device)
    summary = dict(capture_id=ident["capture_id"], model_id=cfg.model_id, benchmark=cfg.benchmark,
                   board=cfg.board, revision=cfg.revision, panels=result,
                   metric="QH" if kind == "qh" else "S2", value=mean(r["value"] for r in result.values()))
    if kind == "qh":
        summary.update(actual_calls=calls, by_position=[mean(r["by_call"][c] for r in result.values()) for c in calls])
    name = f"{a.panel}_{a.mode}" + (f"_g{a.grid:02d}" if a.grid is not None else "")
    text = json.dumps(summary, indent=2, allow_nan=False)
    (root / (name + ".json")).write_text(text+"\n", encoding="utf-8")
    print(text)
