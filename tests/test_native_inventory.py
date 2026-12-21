"""Check the public inventory without loading policies or opening datasets."""

from collections import defaultdict
from pathlib import Path
import ast
import json

import unittest

ROOT = Path(__file__).resolve().parents[1]

def read(name):
    return json.loads((ROOT / "configs" / name).read_text())


class NativeInventoryTest(unittest.TestCase):
    def test_complete_public_bindings(self):
        models = read("model_registry.json")["models"]
        catalog = read("native_assets.json")
        bindings = read("capture_bindings.json")
        queries = read("observations.json")
        latin = read("latin.json")
        ranges = read("coliseum_ranges.json")
        grids = defaultdict(list)
        ids = set()
        for group, rows in queries.items():
            for row in rows:
                scope = (row["benchmark"], row.get("board"))
                label = f"{row['panel_id']}_g{row['grid_id']:02d}"
                grids[scope, label].append(row["observation_slot"])
                permutations = latin[group][str(row["frozen_latin_seed"])]
                assert len(permutations) == 2 and all(sorted(p) == list(range(16)) for p in permutations)
                if scope[1] == "robust":
                    assert row["request_file"] == f"{row['panel_id']}_{row['task_name']}_{row['perturbation']}_o{row['observation_slot']:02d}.msgpack"
                    assert row["source_seed"] > 0
                else:
                    assert row["source_frame"] + 7 < row["length"], row["observation_id"]
                    if scope[1]:
                        for key in ("data", "meta", *("videos/chunk-000/"+cam for cam in row["camera_paths"])):
                            assert row["source_dataset_root"]+"/"+key in ranges[scope[1]]["headers"]
                assert row.get("instruction") or row["task_text"]
                ids.add(row["observation_id"])
        assert len(ids)==544
        assert all(sorted(slots) == list(range(16)) for slots in grids.values())
        seen = set()
        for model in models:
            for cfg in model["benchmarks"]:
                spec = {**model, **cfg}
                cid = cfg["capture_id"]
                assert cid not in seen
                seen.add(cid)
                assert spec["repo_id"] and spec["revision"] not in ("", "main", "unknown")
                assert cfg["asset_key"] in catalog["checkpoint_paths"]
                scope = (cfg["benchmark"], cfg.get("board"))
                assert set(bindings[cid]["grids"]) == {k for s,k in grids if s==scope}, cid
                path, name = cfg["native_factory"].split(":")
                source = ROOT / "src" / (path.replace(".", "/")+".py")
                assert name in {n.name for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef)}
                contract = cfg["native_settings"]
                assert cfg["hidden_width"] == contract["H_width"]
                assert cfg["effective_channels"] == contract["effective_channels"]
                assert len(set(cfg["effective_channels"])) == cfg["scored_channels"]
                assert max(cfg["effective_channels"]) < cfg["noise_shape"][1]
                assert max(cfg["action_q_time_indices"]) < cfg["noise_shape"][0]
                assert cfg["actual_calls"] == [1 + int((cfg["nfe"]-1)*n/4+.5) for n in range(5)]
                assert contract["NFE"] == cfg["nfe"]
                assert cfg["s2_seed_base"] in (613091,6142001)
                board=cfg["s2_reference_board"]
                assert any(s == (scope[0],board) for s,k in grids)
        assert seen == set(bindings) and len(seen)==69 and len(models)==31
        tasks={r["task_id"] for r in queries["dojo_readout_fix"]}
        assert tasks == set(read("native/inputs/manifest/dojo_smol_processors.json")["selected"])
