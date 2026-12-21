"""Orbax-to-Torch parameter layout mapping following the OpenPI converter."""
from __future__ import annotations

import torch


def flatten_params(tree, prefix=()):
    result = {}
    for key, value in tree.items():
        path = (*prefix, key)
        if isinstance(value, dict):
            result.update(flatten_params(value, path))
        else:
            result['/'.join(path)] = value
    return result


def map_orbax_params(params, *, device='cpu', pi05=True):
    source = flatten_params(params)
    mapped, consumed = {}, []

    def take(key, expert=False):
        value = source.pop(key)
        consumed.append(key)
        tensor = value if isinstance(value, torch.Tensor) else torch.from_dlpack(value)
        return tensor.to(device=device, dtype=torch.float32 if expert else torch.bfloat16)

    def put(key, value):
        if key in mapped:
            raise ValueError(f'duplicate destination: {key}')
        mapped[key] = value.contiguous()

    p = 'PaliGemma/'
    vision = 'paligemma_with_expert.paligemma.model.vision_tower.vision_model.'
    put(vision + 'embeddings.patch_embedding.weight', take(p+'img/embedding/kernel').permute(3,2,0,1))
    put(vision + 'embeddings.patch_embedding.bias', take(p+'img/embedding/bias'))
    position = take(p+'img/pos_embedding')
    put(vision + 'embeddings.position_embedding.weight', position.reshape(-1, position.shape[-1]))
    blocks = {}
    vbase = p+'img/Transformer/encoderblock/'
    for old, new in [('LayerNorm_0', 'layer_norm1'), ('LayerNorm_1', 'layer_norm2')]:
        blocks[new+'.weight'] = take(vbase+old+'/scale')
        blocks[new+'.bias'] = take(vbase+old+'/bias')
    for old, new in [('Dense_0','fc1'),('Dense_1','fc2')]:
        blocks['mlp.'+new+'.weight'] = take(vbase+'MlpBlock_0/'+old+'/kernel').transpose(-1,-2)
        blocks['mlp.'+new+'.bias'] = take(vbase+'MlpBlock_0/'+old+'/bias')
    for old,new in [('key','k_proj'),('value','v_proj'),('query','q_proj'),('out','out_proj')]:
        weight = take(vbase+'MultiHeadDotProductAttention_0/'+old+'/kernel')
        bias = take(vbase+'MultiHeadDotProductAttention_0/'+old+'/bias')
        width = position.shape[-1]
        blocks['self_attn.'+new+'.weight'] = weight.reshape(weight.shape[0], -1, width).transpose(-1,-2)
        blocks['self_attn.'+new+'.bias'] = bias.reshape(bias.shape[0], -1)
    depth = next(iter(blocks.values())).shape[0]
    for i in range(depth):
        for name,value in blocks.items():
            put(vision+f'encoder.layers.{i}.'+name, value[i])
    put(vision+'post_layernorm.weight', take(p+'img/Transformer/encoder_norm/scale'))
    put(vision+'post_layernorm.bias', take(p+'img/Transformer/encoder_norm/bias'))
    trunk = 'paligemma_with_expert.paligemma.'
    put(trunk+'model.multi_modal_projector.linear.weight', take(p+'img/head/kernel').T)
    put(trunk+'model.multi_modal_projector.linear.bias', take(p+'img/head/bias'))
    embedding = take(p+'llm/embedder/input_embedding')
    put(trunk+'model.language_model.embed_tokens.weight', embedding)
    # The published trunk head is tied to its input embedding.
    mapped[trunk+'lm_head.weight'] = mapped[trunk+'model.language_model.embed_tokens.weight']

    for expert in (False, True):
        suffix = '_1' if expert else ''
        target = 'paligemma_with_expert.gemma_expert.model.' if expert else trunk+'model.language_model.'
        q = take(p+f'llm/layers/attn/q_einsum{suffix}/w', expert)
        kv = take(p+f'llm/layers/attn/kv_einsum{suffix}/w', expert)
        out = take(p+f'llm/layers/attn/attn_vec_einsum{suffix}/w', expert)
        gate = take(p+f'llm/layers/mlp{suffix}/gating_einsum', expert)
        linear = take(p+f'llm/layers/mlp{suffix}/linear', expert)
        norms = {}
        for old,new in [('pre_attention_norm','input_layernorm'),('pre_ffw_norm','post_attention_layernorm')]:
            old = p+f'llm/layers/{old}{suffix}/'
            if expert and pi05:
                norms[new+'.dense.weight'] = take(old+'Dense_0/kernel', expert).transpose(-1,-2)
                norms[new+'.dense.bias'] = take(old+'Dense_0/bias', expert)
            else:
                norms[new+'.weight'] = take(old+'scale', expert)
        for i in range(q.shape[0]):
            layer = target+f'layers.{i}.'
            width = q.shape[-2]
            put(layer+'self_attn.q_proj.weight', q[i].permute(0,2,1).reshape(-1,width))
            put(layer+'self_attn.k_proj.weight', kv[i,0,0].T)
            put(layer+'self_attn.v_proj.weight', kv[i,1,0].T)
            # Expert is [heads,head_dim,width]; trunk is [heads,width,head_dim].
            output = out[i].reshape(-1,width).T if expert else out[i].permute(2,0,1).reshape(-1,width)
            put(layer+'self_attn.o_proj.weight', output)
            put(layer+'mlp.gate_proj.weight', gate[i,0].T)
            put(layer+'mlp.up_proj.weight', gate[i,1].T)
            put(layer+'mlp.down_proj.weight', linear[i].T)
            for name,value in norms.items():
                put(layer+name, value[i])
        final = p+f'llm/final_norm{suffix}/'
        if expert and pi05:
            put(target+'norm.dense.weight', take(final+'Dense_0/kernel',expert).T)
            put(target+'norm.dense.bias', take(final+'Dense_0/bias',expert))
        else:
            put(target+'norm.weight', take(final+'scale',expert))
    projections = ['action_in_proj','action_out_proj'] + (['time_mlp_in','time_mlp_out'] if pi05 else
        ['state_proj','action_time_mlp_in','action_time_mlp_out'])
    for key in projections:
        put(key+'.weight', take(key+'/kernel',True).T)
        put(key+'.bias', take(key+'/bias',True))
    if source:
        raise ValueError(f'unconsumed Orbax parameters: {list(source)[:12]}')
    return mapped, consumed


def strict_model_mapping(mapped, expected):
    """Adapt only known wrapper spellings; unused expert lm_head is removed."""
    result = {}
    for key,value in mapped.items():
        variants = [key, key.replace('.vision_tower.vision_model.', '.vision_tower.'),
                    key.replace('.paligemma.model.language_model.', '.paligemma.language_model.')]
        target = next((name for name in variants if name in expected), None)
        if target is None or target in result:
            raise ValueError(f'unknown/duplicate Torch parameter: {key}')
        if value.shape != expected[target].shape:
            raise ValueError(f'shape mismatch: {key}: {value.shape} != {expected[target].shape}')
        result[target] = value
    if set(result) != set(expected):
        raise ValueError(f'missing Torch parameters: {sorted(set(expected)-set(result))[:12]}')
    return result
