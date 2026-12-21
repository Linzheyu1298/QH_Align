#!/usr/bin/env python3
"""Rebuild the 192 static reset requests from public USD scenes on one CUDA device."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from historical_settings import INPUT_GROUPS
from native_backends.resets.storage import CACHE, REQUESTS

CODE = CACHE / "code/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark"
ASSETS = CACHE / "scene_assets/geniesim_assets"


def jobs():
    for row in INPUT_GROUPS["coliseum_robust_reset"]:
        task, perturb = row["task_name"], row["perturbation"]
        name = f"g2op_if_{task}" if perturb == "normal" else f"g2op_robust_{perturb}_{task}"
        yield dict(row, source_yaml=str(CODE / "config" / (name+".yaml")))


def scenes(rows):
    from prepare_native_assets import upstream_code, snapshot

    upstream_code(dict(repo="AgibotTech/genie_sim", revision=rows[0]["data_revision"],
                       path="coliseum/scenes/code/genie_sim"))
    folders = {"robot/G2_omnipicker/*", str(Path("background") / "home" / "home_b_aligned" / "*")}
    sources = set()
    for job in rows:
        relative = Path(job["task_name"]) / str(job["original_scene_instance"]) / "scene.usda"
        if relative in sources:
            continue
        sources.add(relative)
        raw = (CODE / "benchmark/config/llm_task" / relative).read_text()
        for ref in re.findall(r"@/geniesim_assets/([^@]+)@", raw):
            folders.add(str(Path(ref).parent / "*"))
        out = CACHE / "scene_overrides" / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(raw.replace("/geniesim_assets/", str(ASSETS)+"/"))
    snapshot("agibot-world/GenieSimAssets", "main", ASSETS, sorted(folders), dataset=True)


def compose(args):
    from native_backends.resets import prepare_render_scene, robot_kinematics

    if not (CACHE / "audit/render_preflight/source_robot_FK.json").exists():
        args.job_index = None
        prepare_render_scene.main(args)
        args.inspect_only = False
        robot_kinematics.main(args)
    for i in args.indices:
        if not (CACHE / f"renderer_inputs/job_{i:03d}/render_scene.usda").exists() or not (
            CACHE / f"manifest/simulation/render_scenes/job_{i:03d}.json"
        ).is_file():
            args.job_index = i
            prepare_render_scene.main(args)


def pack(args):
    import msgpack
    from torchvision.io import read_image, ImageReadMode, encode_jpeg
    from native_backends.resets.camera_augmentation import CameraAugmentation

    REQUESTS.mkdir(parents=True, exist_ok=True)
    for i in args.indices:
        row = args.jobs[i]
        record = json.loads((CACHE / f"audit/rendered_observations/job_{i:03d}.json").read_text())
        scene = json.loads((CACHE / record["source_scene_metadata"]).read_text())
        if record["job"]["observation_id"] != row["observation_id"] or scene["actual_prompt"] != row["instruction"]:
            raise ValueError(f"Reset identity mismatch for job {i}")
        images = {c["name"]: read_image(c["image"], mode=ImageReadMode.RGB).cuda() for c in record["cameras"]}
        if set(images) != {"head", "hand_left", "hand_right"}:
            raise ValueError("Three camera images required")
        if row["perturbation"] == "camqualgen":
            config = json.loads(Path(scene["source_evaluation_config"]).read_text())["generalization"]["camera"]
            images, _ = CameraAugmentation(row["source_seed"] + 61200000).apply(images, config)
        encoded = {k: dict(encoding="JPEG", height=x.size(1), width=x.size(2),
                           image_data=bytes(encode_jpeg(x.cpu(), quality=95).tolist())) for k, x in images.items()}
        params = dict(images=encoded, states=scene["kinematic_states"], prompt=row["instruction"],
                      robot_type="G2", task_name=row["task_name"], episode_idx=0, episode_done=False)
        dest = REQUESTS / row["request_file"]
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(msgpack.packb(dict(method="infer", params=params), use_bin_type=True))
        tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("assets", "compose", "render", "pack"))
    parser.add_argument("--panel", choices=("B0", "B1", "both"), default="both")
    args = parser.parse_args()
    args.jobs = list(jobs())
    args.indices = [i for i, row in enumerate(args.jobs) if args.panel in ("both", row["panel_id"])
                    and not (REQUESTS / row["request_file"]).exists()]
    if args.stage != "assets":
        if os.getenv("MUJOCO_GL") != "egl" or os.getenv("PYOPENGL_PLATFORM") != "egl":
            parser.error("Run with scripts/with_nvidia_egl.sh")
        if not os.getenv("CUDA_VISIBLE_DEVICES") or "," in os.environ["CUDA_VISIBLE_DEVICES"]:
            parser.error("Expose exactly one free CUDA GPU")
    if args.stage == "assets":
        scenes(args.jobs)
    elif args.stage == "compose":
        compose(args)
    elif args.stage == "render":
        from native_backends.resets import render_observations
        render_observations.main(args)
    else:
        pack(args)
