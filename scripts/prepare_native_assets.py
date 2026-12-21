#!/usr/bin/env python3
"""Materialize one public model and its selected observations on the data disk."""
from __future__ import annotations

import argparse
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from urllib.parse import quote, urlencode
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import requests
from historical_settings import capture_grids, model_settings
from paths import CONFIG_ROOT, CACHE_ROOT, DATASETS_ROOT, MODELS_ROOT, OVERLAYS_ROOT
from native_backends.layout import ROOT

CATALOG = json.loads((CONFIG_ROOT / "native_assets.json").read_text())
HF = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
SESSION = requests.Session()
SESSION.trust_env = False
DOJO = "RoboDojo-Benchmark/RoboDojo"
DOJO_REV = "269457a3b42d8d0ae69898a601f2c1487c2f826e"


def target(root, name):
    rel = Path(name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("Unsafe archive member")
    return root / rel


def write_file(dest, source):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + f".{os.getpid()}.part")
    with tmp.open("wb") as handle:
        shutil.copyfileobj(source, handle)
    tmp.replace(dest)


def get(url, **kwargs):
    headers = kwargs.pop("headers", {})
    if url.startswith("https://huggingface.co/") and os.getenv("HF_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["HF_TOKEN"]
    r = SESSION.get(url, timeout=(20, 180), headers=headers, **kwargs)
    r.raise_for_status()
    return r


def fetch(url, path):
    if not path.is_file():
        with get(url, stream=True) as r:
            r.raw.decode_content = True
            write_file(path, r.raw)
    return path


def link(dest, source):
    if dest.is_symlink() and dest.resolve() == source.resolve():
        return
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(f"Asset destination already in use: {dest.name}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.symlink_to(source.resolve(), target_is_directory=source.is_dir())


def snapshot(repo, rev, root, patterns=None, prefix="", dataset=False):
    kind = "datasets" if dataset else "models"
    resource = ("datasets/" if dataset else "") + repo
    info = get(f"{HF}/api/{kind}/{repo}/revision/{rev}").json()
    count = 0
    for entry in info["siblings"]:
        name = entry["rfilename"]
        if prefix and not name.startswith(prefix.rstrip("/")+"/"):
            continue
        local = name[len(prefix.rstrip("/"))+1:] if prefix else name
        if patterns and not any(fnmatch(local, p) for p in patterns):
            continue
        fetch(f"{HF}/{resource}/resolve/{rev}/{quote(name)}", target(root, local))
        count += 1
    if not count:
        raise FileNotFoundError(f"No matching files in {repo}/{prefix}")


def upstream_code(spec):
    dest = ROOT / spec["path"]
    path = fetch(f"https://codeload.github.com/{spec['repo']}/tar.gz/{spec['revision']}",
                 CACHE_ROOT / "code" / (spec["revision"] + ".tar.gz"))
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.isfile():
                continue
            file = target(dest, member.name.partition("/")[2])
            if not file.exists():
                write_file(file, archive.extractfile(member))


def weights(spec):
    key = spec["asset_key"]
    root = MODELS_ROOT / key
    repo, revision = spec["repo_id"], spec["revision"]
    if spec["provider"] == "huggingface":
        snapshot(repo, revision, root)
    elif spec["provider"] == "gcs":
        bucket, prefix = repo.removeprefix("gs://").split("/", 1)
        params = {"prefix": prefix + "/", "fields": "nextPageToken,items(name)"}
        while True:
            page = get(f"https://storage.googleapis.com/storage/v1/b/{bucket}/o", params=params).json()
            for item in page["items"]:
                name = item["name"]
                if not name.endswith("/"):
                    fetch(f"https://storage.googleapis.com/{bucket}/{quote(name)}",
                          target(root, name[len(prefix)+1:]))
            if "nextPageToken" not in page:
                break
            params["pageToken"] = page["nextPageToken"]
    elif spec["provider"] == "modelscope" and key == "m34":
        filename = "ABot_M0_Pretrain.pt"
        fetch(f"https://modelscope.cn/models/{repo}/resolve/{revision}/{filename}", root / filename)
    elif spec["provider"] == "modelscope":
        url = f"https://modelscope.cn/models/{repo}/resolve/{revision}/pi0_base.zip"
        with zipfile.ZipFile(fetch(url, CACHE_ROOT / "pi0_base.zip")) as archive:
            for name in archive.namelist():
                if name.endswith("/"):
                    continue
                out = target(root, name.removeprefix("pi0_base/"))
                if not out.exists():
                    with archive.open(name) as fp:
                        write_file(out, fp)
    else:
        raise ValueError(spec["provider"])
    link(ROOT / CATALOG["checkpoint_paths"][key], root)


def profiles(mid, ident):
    for p in (CONFIG_ROOT / "native").rglob("*"):
        if p.is_file():
            link(ROOT / p.relative_to(CONFIG_ROOT / "native"), p)
    for folder in OVERLAYS_ROOT.glob("*"):
        if folder.is_dir():
            for parent in ("generation/runtime", "foundation/runtime", "shared/assets/runtime"):
                link(ROOT / parent / folder.name, folder)
            if folder.name == "xvla_py312_overlay":
                link(ROOT / "envs/xvla_py312_overlay_55", folder)
    if str(mid) in CATALOG["processor_prefixes"]:
        prefix = CATALOG["processor_prefixes"][str(mid)]
        repo = "hxma/internvla_a15_robodojo_60k" if mid == 10 else DOJO
        snapshot(repo, "main" if mid == 10 else DOJO_REV, ROOT / f"inputs/flat_lr_metadata/m{mid:02d}",
                 ["*.json", "*.model", "*.py", "*.txt"], prefix, dataset=mid != 10)
    if mid == 6:
        manifest = json.loads((ROOT / "inputs/manifest/dojo_smol_processors.json").read_text())
        for task, row in manifest["selected"].items():
            for filename in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json",
                             "policy_preprocessor_step_5_normalizer_processor.safetensors",
                             "policy_postprocessor_step_0_unnormalizer_processor.safetensors"):
                query = urlencode(dict(Revision=manifest["source_revision"], FilePath=row["prefix"]+"/"+filename, Source="SDK"))
                fetch(f"https://modelscope.cn/api/v1/datasets/{DOJO}/repo?{query}",
                      ROOT / "inputs/dojo/smol_processors" / task / filename)
    if mid in (1, 4, 9, 14, 15):
        fetch("https://storage.googleapis.com/big_vision/paligemma_tokenizer.model",
              ROOT / "tokenizers/paligemma_tokenizer.model")
    if mid in (1, 4) and ident["benchmark"] == "robocasa365":
        pi = "pi05" if mid == 1 else "pi0"
        info = json.loads((CONFIG_ROOT / "pi_series_model_paths.json").read_text())["models"]
        stats = info[f"{pi}_robocasa_human300_stats"]
        repo, rev = stats["upstream"].split("@")
        fetch(f"{HF}/{repo}/resolve/{rev}/{stats['norm_stats_subpath']}", ROOT / "casa" / pi / "norm_stats.json")
    if mid == 19:
        key = "ckpt/RoboDojo/Xiaomi_Robotics_0/RoboDojo-sim-arx_x5-ee-0/config.py"
        fetch(f"{HF}/datasets/{DOJO}/resolve/{DOJO_REV}/{key}", ROOT / "generation/models/native_bench_recipes" / key)
    if mid == 31:
        link(ROOT / "inputs/assets/coliseum_lingbotv2", MODELS_ROOT / "m31")
        link(ROOT / "inputs/coliseum_input_sources/lingbotv2", ROOT / "paired/code/lingbotv2")
    if mid == 34:
        link(ROOT / "paired/models/abot_vlm_processor", ROOT / "generation/models/qwen4_processor")
    if mid == 50:
        import pickle
        import torch
        # The upstream wrapper requires arrays in a local pickle.
        arrays = json.loads((ROOT / "inputs/hy_norm.json").read_text())
        payload = {k: torch.tensor(v, dtype=torch.float32).numpy() for k, v in arrays.items()}
        file = ROOT / "inputs/dojo/hy_stats/norm_stats.pkl"
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_bytes(pickle.dumps(dict(payload, first_frame=None)))
    if mid == 56:
        link(MODELS_ROOT / "m56/qwen25", ROOT / "inputs/assets/lingbot_qwen")


def read_parts(parts, start, size):
    buf = bytearray()
    for part in parts:
        length = part.get("bytes", start+size)
        if start >= length:
            start -= length
            continue
        count = min(length-start, size-len(buf))
        headers = {"Range": f"bytes={start}-{start+count-1}", "Accept-Encoding": "identity"}
        with get(part["source_url"], headers=headers, stream=True) as r:
            if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                raise IOError("Publisher must support byte ranges for the Coliseum archive")
            buf.extend(r.raw.read(count))
        if len(buf) == size:
            return bytes(buf)
        start = 0
    raise EOFError("Incomplete public TAR member")


def coliseum(rows, dest):
    import io

    board = rows[0]["board"]
    if board == "robust":
        missing = [r["request_file"] for r in rows if not (dest / "observations" / r["request_file"]).is_file()]
        if missing:
            raise FileNotFoundError(f"Supply {len(missing)} frozen reset requests in robocoliseum/observations")
        return
    archive = json.loads((CONFIG_ROOT / "coliseum_ranges.json").read_text())[board]
    groups = {}
    for row in rows:
        base, ep = row["source_dataset_root"], row["episode_index"]
        files = [("meta", "info.json"), ("data", f"chunk-000/episode_{ep:06d}.parquet")]
        files += [("videos/chunk-000/"+cam, f"episode_{ep:06d}.mp4") for cam in row["camera_paths"]]
        for folder, suffix in files:
            group = base+"/"+folder
            name = group+"/"+suffix
            if not target(dest, name).exists():
                groups.setdefault(group, set()).add(name)
    for group, wanted in groups.items():
        pos = archive["headers"][group]
        while wanted:
            block = read_parts(archive["parts"], pos, 512)
            info = tarfile.TarInfo.frombuf(block, "utf-8", "strict")
            if not (info.name+"/").startswith(group+"/"):
                raise FileNotFoundError(sorted(wanted))
            if info.name in wanted:
                write_file(target(dest, info.name), io.BytesIO(read_parts(archive["parts"], pos+512, info.size)))
                wanted.remove(info.name)
            pos += 512 + ((info.size+511)//512)*512


def datasets(bench, rows):
    root = DATASETS_ROOT / bench
    if bench == "robocoliseum":
        coliseum(rows, root)
        return
    for row in rows:
        if bench == "robodojo":
            fetch(row["source_url"], root / row["source_path"])
        elif bench == "robotwin":
            out = target(root, row["selected_member"])
            if not out.exists():
                archive_path = CACHE_ROOT / row["source_path"].partition("!")[0]
                with zipfile.ZipFile(fetch(row["source_url"], archive_path)) as archive:
                    with archive.open(row["selected_member"]) as fp:
                        write_file(out, fp)
        else:
            layout = row["episode_layout"]
            keys = ["data"]+[k.removesuffix("/chunk_index") for k in layout if k.startswith("videos/") and k.endswith("/chunk_index")]
            for key in keys:
                chunk = layout[key+"/chunk_index"]
                index = layout[key+"/file_index"]
                ext = "parquet" if key == "data" else "mp4"
                path = f"{key}/chunk-{chunk:03d}/file-{index:03d}.{ext}"
                fetch(f"{HF}/datasets/{row['dataset']}/resolve/{row['data_revision']}/{path}", root / row["task_id"] / path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", type=int, required=True)
    p.add_argument("--benchmark", required=True)
    p.add_argument("--board")
    p.add_argument("--panel", default="both", choices=("B0", "B1", "both"))
    p.add_argument("--only", choices=("model", "data", "all"), default="all")
    p.add_argument("--s2", action="store_true", help="Select demonstration windows for the robust reference")
    a = p.parse_args()
    spec = model_settings(a.model_id, a.benchmark, a.board)["identity"]
    if a.only != "data":
        weights(spec)
        for code in CATALOG["code"]:
            if a.model_id in code["models"]:
                upstream_code(code)
        for component in CATALOG["components"]:
            if a.model_id in component["models"]:
                snapshot(component["repo"], component["revision"], ROOT / component["path"], component["patterns"])
        profiles(a.model_id, spec)
    if a.only != "model":
        board = "instruction" if a.s2 and a.board == "robust" else a.board
        panels = ("B0", "B1") if a.panel == "both" else (a.panel,)
        rows = [r for panel in panels for g in capture_grids(a.benchmark, board, panel) for r in g["observations"]]
        datasets(a.benchmark, rows)
    print(f"Prepared {a.only} for {spec['capture_id']} ({a.panel})")


if __name__ == "__main__":
    main()
