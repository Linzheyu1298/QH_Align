"""Task-specific SmolVLA branches with one identical RoboDojo processor pair."""
from __future__ import annotations
import copy
import os
from pathlib import Path
import sys
import types
import torch
from .common import DATA,ROOT

PREVIOUS=DATA/'shared'
BASE=PREVIOUS/'assets/weights/SmolVLA/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
VLM=PREVIOUS/'assets/smol_vlm_config/7b375e1b73b11138ff12fe22c8f2822d8fe03467'


def native_imports():
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.processor import (PolicyProcessorPipeline,batch_to_transition,transition_to_batch,
        policy_action_to_transition,transition_to_policy_action)
    def make_processors(config,*,pretrained_path,preprocessor_overrides,postprocessor_overrides):
        # This is the native factory's serialized-pipeline branch for SmolVLA;
        # import it directly to avoid importing unrelated optional GR00T code.
        pre=PolicyProcessorPipeline.from_pretrained(pretrained_model_name_or_path=pretrained_path,
            config_filename='policy_preprocessor.json',overrides=preprocessor_overrides,
            to_transition=batch_to_transition,to_output=transition_to_batch)
        post=PolicyProcessorPipeline.from_pretrained(pretrained_model_name_or_path=pretrained_path,
            config_filename='policy_postprocessor.json',overrides=postprocessor_overrides,
            to_transition=policy_action_to_transition,to_output=transition_to_policy_action)
        return pre,post
    return SmolVLAConfig,SmolVLAPolicy,make_processors
