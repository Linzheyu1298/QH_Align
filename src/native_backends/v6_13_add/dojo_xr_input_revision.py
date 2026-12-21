"""Dojo XR1/XR0 original graph and profile with exact publisher PIL resize."""
import importlib.util
import json

import torch
from PIL import Image

from . import ROOT
from native_backends.v6_12.physical_change.custom_native import XrNative


REVISION = 'dojo_XR_original_PIL_resize.1'


def original_io(module):
    path=module.CODE/'mibot/utils/io.py'
    spec=importlib.util.spec_from_file_location('_dojo_original_XR_image_io',path)
    result=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result,path


def exact_resize(module,image,device):
    reference,_=original_io(module)
    source=Image.fromarray(image.permute(1,2,0).contiguous().cpu().numpy())
    target=reference.resize_image(source,factor=32,max_pixels=160000 if module.__name__.endswith('xr1') else 90000)
    # Image transport only; all native processor/model arithmetic stays CUDA.
    return torch.frombuffer(bytearray(target.tobytes()),dtype=torch.uint8).reshape(
        target.height,target.width,3).permute(2,0,1).to(device)


class Native(XrNative):
    def __init__(self,mid,bench,board=None):
        if mid not in (16,19) or bench!='robodojo' or board is not None:
            raise ValueError('published Dojo XR1/XR0 profiles required')
        super().__init__(mid,bench)
        self.previous_resize=self.module.resize
        self.module.resize=lambda image,device:exact_resize(self.module,image,device)
        self.model.eval().requires_grad_(False)
        updates=dict(
            implementation_revision=REVISION,
            image_processing='unchanged native publisher PIL resize_image bicubic then existing original fast CUDA processor',
            original_image_source=str(self.module.CODE/'mibot/utils/io.py'),
            original_image_source_revision='128e626278ef753fa8a86b16e3425a6359388b4c',
            scope='only restore publisher resize; original Dojo state, prompt, action mask, statistics, complete network and solver retained',
            shared_historical_source_modified=False,
            output_coordinate_space='normalized native model space',
        )
        self.identity.update(updates)
        self.contract.update(updates)
