"""Local scratch space for CUDA scene preparation and camera images."""
import json
import os
from pathlib import Path

BASE = Path(os.environ["QH_ALIGN_DATA_ROOT"]).resolve()
ROOT = CACHE = BASE / "native/coliseum/scenes"
REQUESTS = Path(os.environ.get("QH_ALIGN_DATASETS_ROOT", BASE / "datasets")) / "robocoliseum/observations"


def document(path, data):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(path)
