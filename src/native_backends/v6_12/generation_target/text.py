"""Encode the exact query instruction once using the publisher's T5 wrapper."""
from functools import lru_cache
import importlib.util
import torch
from . import CACHE


@lru_cache(maxsize=1)
def _encoder():
    source = CACHE / "code/XPolicyLab/policy/RDT_1B/rdt/models/multimodal_encoder/t5_encoder.py"
    spec = importlib.util.spec_from_file_location("native_rdt_t5", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.T5Embedder("cuda:0", from_pretrained=str(CACHE / "models/t5_original_encoder_bf16"),
                             model_max_length=1024, local_files_only=True, torch_dtype=torch.bfloat16)


@lru_cache(maxsize=128)
def encode(prompt):
    embedding, mask = _encoder().get_text_embeddings([prompt])
    return dict(embedding=embedding, attention_mask=mask, prompt=prompt)
