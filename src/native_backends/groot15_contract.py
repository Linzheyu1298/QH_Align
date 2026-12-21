#!/usr/bin/env python3
"""Construct the N1.5 architecture with PyTorch SDPA using the local Eagle constructor."""
from __future__ import annotations
from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
import json
import os
import sys
import types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from native_backends.layout import SHARED as ROOT


def imports():
    os.environ.update({'USE_TF':'0','USE_FLAX':'0','HF_HUB_OFFLINE':'1',
        'TRANSFORMERS_OFFLINE':'1','HF_HOME':str(_assets/'cache/huggingface')})
    source=ROOT/'assets/runtime/groot_n15_source'
    sys.path[:0]=[str(ROOT/'assets/runtime/groot15_deps'),str(source)]
    # Import model classes directly, without eager dataset-policy wrappers.
    package=types.ModuleType('gr00t.model')
    package.__path__=[str(source/'gr00t/model')]
    sys.modules['gr00t.model']=package
    import torch
    from transformers import PretrainedConfig
    radio=types.ModuleType('gr00t.model.backbone.eagle2_hg_model.radio_model')
    class UnusedRADIO(torch.nn.Module):
        def __init__(self,*args,**kwargs):
            raise RuntimeError('The N1.5 checkpoint uses SigLIP, not RADIO')
    radio.RADIOModel=UnusedRADIO
    radio.RADIOConfig=PretrainedConfig
    sys.modules[radio.__name__]=radio
    from gr00t.model.backbone.eagle2_hg_model.configuration_eagle2_5_vl import Eagle2_5_VLConfig
    from gr00t.model.backbone.eagle2_hg_model.modeling_eagle2_5_vl import Eagle2_5_VLForConditionalGeneration
    from gr00t.model.backbone.eagle_backbone import EagleBackbone, DEFAULT_EAGLE_PATH
    from transformers import Qwen3ForCausalLM, SiglipVisionModel
    import gr00t.model.gr00t_n1 as native

    class LocalEagle(EagleBackbone):
        def __init__(self, tune_llm=False, tune_visual=False, select_layer=-1,
                reproject_vision=False, use_flash_attention=False, load_bf16=False,
                eagle_path=None, project_to_dim=1536):
            torch.nn.Module.__init__(self)
            assert not reproject_vision
            config=Eagle2_5_VLConfig.from_json_file(str(Path(DEFAULT_EAGLE_PATH)/'config.json'))
            assert config.vision_config.model_type=='siglip_vision_model'
            assert config.text_config.architectures==['Qwen3ForCausalLM']
            config._attn_implementation='sdpa'
            config.vision_config._attn_implementation='sdpa'
            config.text_config._attn_implementation='sdpa'
            vision=SiglipVisionModel(config.vision_config)
            language=Qwen3ForCausalLM(config.text_config)
            self.eagle_model=Eagle2_5_VLForConditionalGeneration(config,vision_model=vision,language_model=language)
            self.eagle_linear=torch.nn.Linear(2048,project_to_dim) if project_to_dim is not None else torch.nn.Identity()
            while len(self.eagle_model.language_model.model.layers)>select_layer:
                self.eagle_model.language_model.model.layers.pop(-1)
            self.select_layer=select_layer
            self.set_trainable_parameters(tune_llm,tune_visual)

    native.EagleBackbone=LocalEagle
    return torch,native


def construct(device='meta'):
    torch,native=imports()
    weights=ROOT/'assets/weights/GR00T_N1.5/869830fc749c35f34771aa5209f923ac57e4564e'
    config=native.GR00T_N1_5_Config.from_pretrained(str(weights),local_files_only=True)
    config.backbone_cfg.update(tune_llm=False,tune_visual=False)
    # Meta tensors have no scalar values for distribution argument validation.
    previous=torch.distributions.Distribution._validate_args
    if device=='meta':torch.distributions.Distribution.set_default_validate_args(False)
    try:
        with torch.device(device):
            model=native.GR00T_N1_5(config,local_model_path=str(weights))
    finally:
        torch.distributions.Distribution.set_default_validate_args(previous)
    return model,config,weights


def processor():
    from transformers import AutoTokenizer
    from gr00t.model.backbone.eagle2_hg_model.processing_eagle2_5_vl import Eagle2_5_VLProcessor
    from gr00t.model.backbone.eagle2_hg_model.image_processing_eagle2_5_vl_fast import Eagle2_5_VLImageProcessorFast
    path=ROOT/'assets/runtime/groot_n15_source/gr00t/model/backbone/eagle2_hg_model'
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
    tokenizer.padding_side='left'
    image=Eagle2_5_VLImageProcessorFast.from_pretrained(path,local_files_only=True)
    options=json.loads((path/'processor_config.json').read_text(encoding='utf-8'))
    options.pop('auto_map',None);options.pop('processor_class',None)
    template=json.loads((path/'chat_template.json').read_text(encoding='utf-8'))
    return Eagle2_5_VLProcessor(image_processor=image,tokenizer=tokenizer,
        chat_template=template['chat_template'] if isinstance(template,dict) else template,**options)
