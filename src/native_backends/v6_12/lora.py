"""Zero-output FP32 low-rank adapters for a frozen native policy (exact at step zero)."""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F


class LinearLowRank(nn.Module):
    def __init__(self,base,rank=8,alpha=16):
        super().__init__();self.base=base;self.rank=rank;self.scale=float(alpha)/rank
        base.requires_grad_(False)
        # Keep the immutable native weight first in parameters() traversal.
        # Native timestep encoders use that first parameter to choose dtype.
        self.adapters=nn.ParameterDict({
            'lora_a':nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32)),
            'lora_b':nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))})
        nn.init.kaiming_uniform_(self.lora_a,a=math.sqrt(5))
    @property
    def lora_a(self):return self.adapters['lora_a']
    @property
    def lora_b(self):return self.adapters['lora_b']
    @property
    def weight(self):return self.base.weight
    @property
    def bias(self):return self.base.bias
    def forward(self,value):
        result=self.base(value)
        with torch.autocast(value.device.type,enabled=False):
            change=F.linear(F.linear(value.float(),self.lora_a),self.lora_b)*self.scale
        return result+change.to(result.dtype)


class CategoryLowRank(nn.Module):
    def __init__(self,base,rank=8,alpha=16):
        super().__init__();self.base=base;self.rank=rank;self.scale=float(alpha)/rank
        base.requires_grad_(False)
        categories,inputs,outputs=base.W.shape
        self.adapters=nn.ParameterDict({
            'lora_a':nn.Parameter(torch.empty(categories,inputs,rank,device=base.W.device,dtype=torch.float32)),
            'lora_b':nn.Parameter(torch.zeros(categories,rank,outputs,device=base.W.device,dtype=torch.float32))})
        nn.init.uniform_(self.lora_a,-1/math.sqrt(inputs),1/math.sqrt(inputs))
    @property
    def lora_a(self):return self.adapters['lora_a']
    @property
    def lora_b(self):return self.adapters['lora_b']
    def forward(self,value,category_ids):
        result=self.base(value,category_ids)
        with torch.autocast(value.device.type,enabled=False):
            change=torch.bmm(torch.bmm(value.float(),self.lora_a[category_ids]),self.lora_b[category_ids])*self.scale
        return result+change.to(result.dtype)


def install_head_low_rank(model,rank=8,alpha=16):
    """Adapt every native head linear, including embodiment-specific projectors."""
    model.requires_grad_(False)
    installed=[]
    for name,child in list(model.action_head.named_modules()):
        if not name:continue
        if type(child) is nn.Linear:
            replacement=LinearLowRank(child,rank,alpha)
        elif type(child).__name__=='CategorySpecificLinear':
            replacement=CategoryLowRank(child,rank,alpha)
        else:continue
        parent_name,_,leaf=name.rpartition('.')
        parent=model.action_head.get_submodule(parent_name) if parent_name else model.action_head
        setattr(parent,leaf,replacement);installed.append(name)
    assert installed
    return dict(rank=rank,alpha=alpha,installed_modules=installed,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        initial_low_rank_output='exact zero; original native weights immutable')
