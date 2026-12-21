"""Restore native parameters plus complete discovered random streams and buffers."""
import copy
from contextlib import contextmanager
import random
import sys
import torch


def clone_cache(value):
    import torch
    if isinstance(value,torch.Tensor):return value.detach().clone()
    if isinstance(value,dict):return {k:clone_cache(v) for k,v in value.items()}
    if isinstance(value,list):return [clone_cache(v) for v in value]
    if isinstance(value,tuple):return tuple(clone_cache(v) for v in value)
    # JAX arrays and keys are immutable; KV cache classes need their own copy.
    if type(value).__module__.startswith(('jax','jaxlib')):return value
    return copy.deepcopy(value)


def objects(adapter):
    queue=[adapter];seen=set();out=[]
    while queue:
        obj=queue.pop()
        if id(obj) in seen:continue
        seen.add(id(obj))
        if isinstance(obj,dict):queue.extend(obj.values());continue
        if isinstance(obj,(list,tuple)):queue.extend(obj);continue
        if isinstance(obj,torch.Tensor) or not hasattr(obj,'__dict__'):continue
        out.append(obj)
        if isinstance(obj,torch.nn.Module):queue.extend(obj.children())
        for key,value in vars(obj).items():
            if key in ('policy','processor','processors','runtime','chats','samples_builder','transforms',
                       '_transforms','augmentation','transform','image_transform','tokenizer'):
                queue.append(value)
    return out


class FullReset:
    def __init__(self,adapter):
        self.adapter=adapter;self.cpu=torch.get_rng_state().clone();self.cuda=torch.cuda.get_rng_state().clone()
        self.python=random.getstate();np=sys.modules.get('numpy');self.numpy=np.random.get_state() if np else None
        self.modes=[];self.generators=[];self.caches=[];self.streams=[];self.buffers=[]
        cache_names={'past_key_values','past_key_value','_past_key_values','action_queue','_action_queue',
                     'action_cache','_action_cache','kv_cache','_kv_cache','rng','_rng','rng_key','key','_key'}
        for obj in objects(adapter):
            for name,value in vars(obj).items():
                if name in ('training','_is_train','_training') and isinstance(value,bool):self.modes.append((obj,name,value))
                if isinstance(value,torch.Generator):self.generators.append((value,value.get_state().clone()))
                elif isinstance(value,random.Random):self.streams.append((value,'python',value.getstate()))
                elif np is not None and isinstance(value,np.random.Generator):self.streams.append((value,'numpy_generator',copy.deepcopy(value.bit_generator.state)))
                elif np is not None and isinstance(value,np.random.RandomState):self.streams.append((value,'numpy_random_state',value.get_state()))
                elif name in cache_names:self.caches.append((obj,name,clone_cache(value)))
        policy=getattr(adapter,'policy',None)
        if isinstance(policy,torch.nn.Module):
            self.buffers=[(b,b.detach().clone()) for _,b in policy.named_buffers()]
        self.flags=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                    torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)

    def restore_runtime(self):
        with torch.no_grad():
            for value,snapshot in self.buffers:value.copy_(snapshot.to(value.device))
        for obj,name,value in self.caches:setattr(obj,name,clone_cache(value))
        for obj,name,value in self.modes:setattr(obj,name,value)
        for value,state in self.generators:value.set_state(state)
        for value,kind,state in self.streams:
            if kind=='python':value.setstate(state)
            elif kind=='numpy_generator':value.bit_generator.state=copy.deepcopy(state)
            else:value.set_state(state)
        torch.set_rng_state(self.cpu);torch.cuda.set_rng_state(self.cuda);random.setstate(self.python)
        if self.numpy is not None:sys.modules['numpy'].random.set_state(self.numpy)
        (torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)=self.flags

