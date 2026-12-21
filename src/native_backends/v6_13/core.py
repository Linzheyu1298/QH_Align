import os
from paths import CACHE_ROOT


def bootstrap():
    os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
