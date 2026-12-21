"""Runtime-specific initial native language-prefix hooks, before action experts."""
from contextlib import contextmanager
import torch
from ..supplement.readout import pool


def exact_task_mask(ids,tokenizer,instruction):
    """Return the unique rendered token mask for the task text."""
    row=ids[0];candidates=[]
    for text in dict.fromkeys([instruction,' '+instruction,instruction.strip().lower(),' '+instruction.strip().lower()]):
        encoded=tokenizer(text,add_special_tokens=False)['input_ids']
        if encoded and isinstance(encoded[0],list):encoded=encoded[0]
        if not encoded or len(encoded)>len(row):continue
        tokens=torch.tensor(encoded,device=row.device,dtype=row.dtype)
        matches=(row.unfold(0,len(tokens),1)==tokens).all(-1)
        if int(matches.sum())==1:
            start=matches.nonzero()[0,0]
            mask=(torch.arange(len(row),device=row.device)>=start)&(torch.arange(len(row),device=row.device)<start+len(tokens))
            candidates.append(mask)
    if not candidates:
        # Context-sensitive tokenization can merge the first task character
        # with a prompt boundary. Recover offsets from the actual rendered
        # token sequence, requiring an exact token roundtrip and unique task.
        rendered=tokenizer.decode(row.tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
        for text in dict.fromkeys([instruction,instruction.strip().lower()]):
            marker='Task: '+text+'; Control Mode:'
            if rendered.count(marker)!=1:continue
            start=rendered.index(marker)+len('Task: ');end=start+len(text)
            try:encoded=tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
            except (NotImplementedError,ValueError,TypeError):continue
            restored=torch.tensor(encoded['input_ids'],device=row.device,dtype=row.dtype)
            if restored.shape!=row.shape or not torch.equal(restored,row):continue
            offsets=torch.tensor(encoded['offset_mapping'],device=row.device)
            mask=(offsets[:,0]<end)&(offsets[:,1]>start)
            if bool(mask.any()):return mask[None]
        return None
    # Leading-space variants are tokenization alternatives of the same task.
    return candidates[0][None]


class NativePrefixReadout:
    def __init__(self,adapter,mid):
        self.adapter=adapter;self.mid=mid;self.records={};self.handles=[]
        p=adapter.policy
        if mid==3:
            self.module=p.model.transformer.ln_f
            self.first=p.model.transformer.blocks[0]
            path='policy.model.transformer.ln_f'
        elif mid==7:
            self.module=p.native.language_model.model.norm
            self.first=p.native.language_model.model.layers[0]
            path='policy.native.language_model.model.norm (pool excludes future action slots)'
        elif mid==8:
            self.module=p.model.qwen3_vl_with_expert.und_expert.language_model.norm
            self.first=p.model.qwen3_vl_with_expert.und_expert.language_model.layers[0]
            path='policy.model.qwen3_vl_with_expert.und_expert.language_model.norm; initial prefill before Cosmos/action experts'
        elif mid==10:
            self.module=p.model.qwen3_5_with_expert.qwen3_5.language_model.norm
            self.first=p.model.qwen3_5_with_expert.qwen3_5.language_model.layers[0]
            path='policy.model.qwen3_5_with_expert.qwen3_5.language_model.norm; initial prefill before AR/FM and WAN'
        elif mid==12:
            self.module=p.language_model.model.norm
            self.first=p.language_model.model.layers[0]
            path='policy.language_model.model.norm; native initial VLM before latent planner/action expert'
        elif mid==13:
            self.module=p.model.llm.norm
            self.first=p.model.llm.layers[0].input_layernorm
            path='policy.model.llm.norm; initial merged-attention prefix before action suffix'
        else:raise ValueError(mid)
        self.contract=dict(model_id=mid,core_class=type(p).__name__,P3=path,
            native_norm_class=type(self.module).__name__,language_depth=self._depth(p),
            pooling='GPU FP32 masked mean then window row-L2 in kernel builder',
            native_forward_dtype='unchanged',capture='first native prefix only; hook is observational',
            image_history='native -15/current for A1; current cameras for remaining architectures',
            future_input='excluded by original native inference path',additional_positions='P2-T/P2-V/P2-VT from actual first language layer input; P3-V/P3-T from same final output')
        if mid==3:
            self.vision_module=p.model.vision_backbone.image_vit
            self.vision_kind='molmo_selected_encoder_layers'
            self.contract['P1']='native selected ViT block outputs concatenated as encode_image; before attention pooling/projector; only physically referenced patches'
        elif mid==7:
            self.vision_module=p.native.vision_backbone
            self.vision_kind='tensor'
            self.contract['P1']='complete native FiLM-conditioned DINO/SigLIP visual output before multimodal projection; all actual cameras'
        elif mid in (8,10):
            visual=p.model.qwen3_vl_with_expert.und_expert.visual if mid==8 else p.model.qwen3_5_with_expert.qwen3_5.visual
            self.vision_module=visual.merger.norm
            self.vision_kind='tensor'
            self.contract['P1']='native vision merger norm output before its projection; actual packed image positions'
        elif mid==12:
            self.vision_module=p.vision_model
            self.vision_kind='go1_native_selected'
            self.contract['P1']='native vision_model selected feature output before pixel shuffle/mlp1, excluding discarded CLS'
        elif mid==13:
            self.vision_module=p.model.mm_vision_tower
            self.vision_kind='tensor'
            self.contract['P1']='native mm_vision_tower output before mm_projector, concatenating all actual camera calls'
            self.contract['P2']='input to first language-layer input_layernorm, before normalization; native merged attention invokes the submodule directly, bypassing layer.forward; this is the actual first-layer prefix input'
        if mid==7:
            self.contract['prefix_layout']='BOS, three-camera visual tokens, one proprio token, original task prompt; automatically appended action-boundary space token29871 and350 action slots are excluded from observation pooling'
        if mid==8:
            self.contract['P3_image_scope']='three current-camera Qwen3-VL image-token groups; the complete native policy also receives legal past/current images through its generation expert; inference future-image placeholders are zero'

    def _depth(self,p):
        # Explicit runtime layer paths.
        paths={3:lambda:p.model.transformer.blocks,7:lambda:p.native.language_model.model.layers,
               8:lambda:p.model.qwen3_vl_with_expert.und_expert.language_model.layers,
               10:lambda:p.model.qwen3_5_with_expert.qwen3_5.language_model.layers,
               12:lambda:p.language_model.model.layers,13:lambda:p.model.llm.layers}
        return len(paths[self.mid]())

    def metadata(self,batch,instruction):
        a=self.adapter;mid=self.mid
        if mid==3:
            values=a.inputs(batch);ids=values['input_ids'];native=values.get('attention_mask',torch.ones_like(ids,dtype=torch.bool))
            tokenizer=a.processor.tokenizer;image=ids==a.native_config.image_patch_id
            # Match the task that the native processor actually rendered.
            # Molmo also removes punctuation and joins multiple sentences.
            instruction=a.native._normalize_question_text(instruction)
        elif mid in (8,10):
            values=batch[0][0];ids=values['observation.input_ids'];native=values['observation.attention_mask'].bool()
            tokenizer=a.processor.tokenizer if mid==8 else a.chats['eval'].processor.tokenizer
            config=a.policy.model.qwen3_vl_with_expert.und_expert.config if mid==8 else a.policy.model.qwen3_5_with_expert.qwen3_5.config
            image=ids==config.image_token_id
        elif mid==12:
            values=batch[0];ids=values['input_ids'];native=values['attention_mask'].bool();tokenizer=a.tokenizer
            image=ids==a.policy.img_context_token_id
        elif mid==7:
            values=a.collate(batch,False);ids=values['input_ids'];native=values['attention_mask'].bool();tokenizer=a.processor.tokenizer
            image=None
        else:
            values=batch;ids=values['input_ids'];native=values['attention_mask'].bool();tokenizer=a.tokenizer
            image=None
        task=exact_task_mask(ids,tokenizer,instruction)
        self.ids=ids;self.native=native.bool();self.image=image;self.task=task
        self.span_status='unique_exact_actual_task_token_span' if task is not None else 'task_span_unresolved'

    def masks(self,hidden):
        b,n,_=hidden.shape
        if b!=1:raise ValueError('new mapper admitted at native single-query shape')
        ids=self.ids;native=self.native
        if self.mid in (3,8,10,12):
            if ids.shape[-1]!=n:raise ValueError(('native prefix token length differs',self.mid,ids.shape,n))
            image=self.image;task=self.task
            masks={'native_prefix':{'V':image&native,'T':~image&native,'VT':native}}
            if task is not None:masks['image_task_span']={'V':image&native,'T':task&native&~image,'VT':(image|task)&native}
            return masks
        if self.mid==13:
            visual=n-ids.shape[-1]
            if visual<=0:raise ValueError('DM0 prefix image layout')
            image=torch.ones((b,visual),device=hidden.device,dtype=torch.bool)
            z=torch.zeros_like(image);no=torch.zeros_like(native)
            masks={'native_prefix':{'V':torch.cat((image,no),-1),'T':torch.cat((z,native),-1),'VT':torch.cat((image,native),-1)}}
            if self.task is not None:masks['image_task_span']={'V':masks['native_prefix']['V'],'T':torch.cat((z,self.task&native),-1),'VT':torch.cat((image,self.task&native),-1)}
            return masks
        # OFT injects three cameras and one proprio token after BOS, followed by
        # language and future action placeholders. Those placeholders never pool.
        visual=self.adapter.policy.native.vision_backbone.get_num_patches()*3
        offset=visual+1
        if n<offset+ids.shape[-1]:raise ValueError('OFT actual prefix length')
        V=torch.zeros((b,n),device=hidden.device,dtype=torch.bool);V[:,1:visual+1]=True
        T=torch.zeros_like(V);T[:,:1]=native[:,:1];T[:,offset+1:offset+ids.shape[-1]]=native[:,1:]
        full=V|T;full[:,visual+1]=True
        masks={'native_prefix':{'V':V,'T':T,'VT':full}}
        if self.task is not None:
            task=torch.zeros_like(V);task[:,:1]=self.task[:,:1];task[:,offset+1:offset+ids.shape[-1]]=self.task[:,1:]
            masks['image_task_span']={'V':V,'T':task,'VT':V|task}
        return masks

    def store(self,name,hidden,kind):
        for protocol,masks in self.masks(hidden).items():self.records[name,protocol]=pool(hidden,masks[kind])

    @torch.no_grad()
    def direct_prefix_inputs(self,batch,instructions):
        """DM0's exact frozen image/text embedding function, before layer zero."""
        if self.mid!=13:raise ValueError('direct prefix-input path is DM0-specific')
        self.adapter.policy.eval();self.metadata(batch,instructions[0])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            hidden,_,_=self.adapter.policy.get_prefix_hidden_states(**{
                key:batch[key] for key in ('input_ids','attention_mask','images','image_masks')})
        records={}
        for protocol,masks in self.masks(hidden).items():
            for name,kind in [('P2-V','V'),('P2-T','T'),('P2-VT','VT')]:records[name,protocol]=pool(hidden,masks[kind])
        return records

    @contextmanager
    def capture(self,batch,instructions):
        self.records={};self.prefix_calls=0;self.input_calls=0
        self.visual_pieces=[];self.visual_mask=None
        self.metadata(batch,instructions[0])
        def vision(module,args,output):
            if self.prefix_calls:return
            if self.vision_kind=='molmo_selected_encoder_layers':
                backbone=self.adapter.policy.model.vision_backbone
                value=torch.cat([output[i] for i in backbone.vit_layers],-1)
                if backbone.num_prefix_tokens:value=value[:,backbone.num_prefix_tokens:]
            elif self.vision_kind=='go1_native_selected':
                selected=self.adapter.policy.select_layer
                value=output.last_hidden_state if selected==-1 else output.hidden_states[selected]
                value=value[:,1:]
            else:
                value=output[0] if isinstance(output,tuple) else output
            self.visual_pieces.append(value.reshape(1,-1,value.shape[-1]))
        def molmo_visual_input(module,args,kwargs):
            positions=kwargs.get('pooled_patches_idx',args[1] if len(args)>1 else None)
            images=kwargs.get('images',args[0] if args else None)
            if positions is None or images is None:raise ValueError('Molmo native physical image-patch map absent')
            n=images.shape[1]*images.shape[2]
            legal=positions>=0
            mask=torch.zeros((1,n),device=positions.device,dtype=torch.int32)
            mask.scatter_add_(-1,positions.clamp_min(0).reshape(1,-1),legal.reshape(1,-1).int())
            self.visual_mask=mask>0
        def before(module,args,kwargs):
            if self.input_calls:return
            hidden=kwargs.get('hidden_states',args[0] if args else None)
            if hidden is None:hidden=kwargs.get('x')
            if hidden is None:raise ValueError('native first-layer input missing')
            for name,kind in [('P2-V','V'),('P2-T','T'),('P2-VT','VT')]:self.store(name,hidden,kind)
            self.input_calls+=1
        def final(module,args,output):
            if self.prefix_calls:return
            hidden=output[0] if isinstance(output,tuple) else output
            for name,kind in [('P3-V','V'),('P3-T','T'),('P3-VT','VT')]:self.store(name,hidden,kind)
            self.prefix_calls+=1
        modes=[(m,m.training) for m in self.adapter.policy.modules()]
        try:
            self.handles=[self.first.register_forward_pre_hook(before,with_kwargs=True),self.module.register_forward_hook(final),
                          self.vision_module.register_forward_hook(vision)]
            if self.mid==3:self.handles.append(self.adapter.policy.model.vision_backbone.register_forward_pre_hook(molmo_visual_input,with_kwargs=True))
            yield self
            if not self.visual_pieces:raise RuntimeError('native P1 visual call missing')
            visual=torch.cat(self.visual_pieces,1)
            mask=self.visual_mask if self.visual_mask is not None else torch.ones(visual.shape[:2],device=visual.device,dtype=torch.bool)
            value=pool(visual,mask)
            for protocol in ('native_prefix','image_task_span'):
                self.records['P1-V',protocol]=value
        finally:
            for handle in self.handles:handle.remove()
            self.handles=[]
            for module,mode in modes:module.training=mode
