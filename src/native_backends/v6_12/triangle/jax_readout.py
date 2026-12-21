"""Native JAX prefix capture through an auxiliary return from the same sample."""
import torch
from ..supplement.readout import pool


class JaxPrefixReadout:
    def __init__(self,adapter,mid,action_hidden=False):
        self.adapter=adapter;self.mid=mid;self.handles=[];self.prefix_calls=0
        self.action_hidden=action_hidden
        self.contract=dict(model_id=mid,backend='original specialized_native_openpi JAX',
            P1='native SigLIP encoder_norm output before its original image head',
            P2='native embed_prefix output passed directly into initial PaliGemma prefix call',
            P3='native PaliGemma.llm initial prefix output, after its original final norm, before action-expert suffix',
            capture='same native sample_actions call; initial prefix returned as auxiliary JIT output',
            allocator='platform, preallocate false',buffer_transfer='GPU DLPack, native buffers retained until scoring/pooling boundary',
            pooling='Torch CUDA FP32 masked mean; no raw hidden persistence')
        import jax
        import jax.numpy as jnp
        from flax import linen as linen
        from flax import nnx
        runtime=adapter.runtime
        def execute(selected,frozen,observation,keys):
            model=nnx.merge(runtime.graph,selected,frozen);model.eval()
            def one(obs,key):
                batched=jax.tree.map(lambda x:x[None],obs)
                llm=model.PaliGemma.llm;llm_class=type(llm);model_class=type(model)
                original_call=llm_class.__call__;original_embed=model_class.embed_prefix
                captured=[];masks=[];prefix_embeddings=[];visuals=[]
                def call(this,*args,**kwargs):
                    result=original_call(this,*args,**kwargs)
                    if this is llm and args and isinstance(args[0],list) and args[0][0] is not None and args[0][1] is None:
                        captured.append(result[0][0])
                    return result
                def embed(this,*args,**kwargs):
                    result=original_embed(this,*args,**kwargs)
                    if this is model:
                        masks.append(result[1]);prefix_embeddings.append(result[0])
                    return result
                def intercept(next_fun,args,kwargs,context):
                    result=next_fun(*args,**kwargs)
                    if context.method_name=='__call__' and context.module.name=='encoder_norm':
                        visuals.append(result)
                    return result
                try:
                    llm_class.__call__=call;model_class.embed_prefix=embed
                    with linen.intercept_methods(intercept):
                        if action_hidden:
                            if action_hidden=='generation':from ..generation_target.native_jax import sampler
                            else:from ..hidden_alignment.jax_capture import sampler
                            with sampler(model,mid) as sample:
                                actions,action_values,call_count,native_times=sample(key,batched,num_steps=10)
                            actions=actions[0]
                        else:actions=model.sample_actions(key,batched,num_steps=10)[0]
                    if len(captured)!=1 or len(masks)!=1:raise RuntimeError('JAX initial native prefill identity')
                    if len(visuals)!=len(batched.images):raise RuntimeError('native SigLIP terminal readout camera count')
                    output=(actions,captured[0][0],masks[0][0],prefix_embeddings[0][0],jnp.concatenate(visuals,axis=1)[0])
                    if action_hidden=='generation':return (*output,action_values,call_count,native_times)
                    if action_hidden:return (*output,action_values[:,0],call_count,native_times)
                    return output
                finally:
                    llm_class.__call__=original_call;model_class.embed_prefix=original_embed
            return jax.vmap(one)(observation,keys)
        self.execute=jax.jit(execute)

    def predict(self,batch,items):
        import jax
        import jax.numpy as jnp
        import sentencepiece as spm
        from ..pi import TOKENIZER
        a=self.adapter
        observation=a.runtime.observation(batch['pi_batch'])
        seeds=[i['metadata']['evaluation_seed'] for i in items]
        keys=jax.vmap(jax.random.key)(jnp.asarray(seeds,dtype=jnp.uint32))
        if self.action_hidden:self.action_key_data=torch.from_dlpack(jax.random.key_data(keys)).clone()
        result=self.execute(a.selected_state(),a.runtime.frozen,observation,keys)
        if self.action_hidden:
            output,hidden,native,prefix,vision,action_values,call_count,native_times=result
            if self.action_hidden=='generation':
                # Drop the singleton query axis from vmap output.
                H,x,Y,t,Q,N=action_values
                self.generation_values=(torch.from_dlpack(H)[:,:,0],torch.from_dlpack(x)[:,:,0],
                    torch.from_dlpack(Y)[:,:,0],torch.from_dlpack(t),torch.from_dlpack(Q)[:,0],torch.from_dlpack(N)[:,:,0])
            else:self.action_values=torch.from_dlpack(action_values)
            self.action_native_times=torch.from_dlpack(native_times)
            self.action_call_count=int(torch.from_dlpack(call_count)[0])
        else:output,hidden,native,prefix,vision=result
        jax.block_until_ready((output,hidden,native,prefix,vision))
        H=torch.from_dlpack(hidden);M=torch.from_dlpack(native).bool()
        pi=batch['pi_batch'];text_len=pi.tokens.shape[-1];visual=H.shape[1]-text_len
        if visual<1:raise ValueError('native JAX prefix visual positions missing')
        V=torch.zeros_like(M);V[:,:visual]=True;V&=M
        T=torch.zeros_like(M);T[:,visual:]=pi.token_mask.bool();T&=M
        masks={'native_prefix':{'V':V,'T':T,'VT':M}}
        codec=spm.SentencePieceProcessor(model_file=str(TOKENIZER));task=[];valid=True
        for i,item in enumerate(items):
            text=item['metadata']['instruction'].strip().replace('_',' ').replace('\n',' ')
            proto=codec.encode(f'Task: {text}, State:',return_type='proto')
            ids=[codec.bos_id()]+[p.id for p in proto.pieces]
            row=pi.tokens[i];mask=torch.zeros_like(row,dtype=torch.bool)
            if len(ids)>len(row) or not bool((row[:len(ids)]==torch.tensor(ids,device=row.device,dtype=row.dtype)).all()):valid=False;break
            spans=[False]+[p.begin<6+len(text) and p.end>6 for p in proto.pieces]
            mask[:len(ids)]=torch.tensor(spans,device=row.device,dtype=torch.bool);task.append(mask)
        if valid:
            strict=torch.zeros_like(M);strict[:,visual:]=torch.stack(task);strict&=M
            masks['image_task_span']={'V':V,'T':strict,'VT':V|strict}
        self.span_status='exact_rendered_task_span_verified' if valid else 'task_span_unresolved'
        records={}
        for protocol,by_kind in masks.items():
            for name,kind in [('P3-V','V'),('P3-T','T'),('P3-VT','VT')]:records[name,protocol]=pool(H,by_kind[kind])
            prefix_torch=torch.from_dlpack(prefix)
            for name,kind in [('P2-V','V'),('P2-T','T'),('P2-VT','VT')]:records[name,protocol]=pool(prefix_torch,by_kind[kind])
            visual_torch=torch.from_dlpack(vision)
            if visual_torch.shape[1]!=visual:raise ValueError('native SigLIP patch/PaliGemma image-token alignment')
            records['P1-V',protocol]=pool(visual_torch,M[:,:visual])
        physical=a.unnormalize(torch.from_dlpack(output)[...,:14].float(),'actions')
        if self.mid==15:physical=physical+batch['physical_state'][:,None]*a.joint_delta_mask
        self.prefix_calls=1
        return physical.float(),records
