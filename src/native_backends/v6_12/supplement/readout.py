"""Scoped native PyTorch readouts; vectors never leave the GPU for storage."""
from contextlib import contextmanager
import torch


def pool(hidden,mask):
    if not hidden.is_cuda or not mask.is_cuda:raise ValueError('readout pooling requires CUDA')
    count=mask.sum(-1)
    value=(hidden.float()*mask[...,None]).sum(-2)/count.clamp_min(1)[...,None]
    norm=value.norm(dim=-1)
    return value,dict(token_count=count,pre_L2_norm=norm,valid=(count>0)&(norm>0)&torch.isfinite(value).all(-1))


class G0Readout:
    """G0: prefill intermediates expose native scaling and absent-final-norm case."""
    def __init__(self,adapter):
        self.adapter=adapter;self.core=adapter.policy.model
        self.records={};self.handles=[];self.joint_captures=0
        self.contract=dict(model_id=9,core_class=type(self.core).__name__,
            P1='vision_tower.vision_model.post_layernorm output',P2_V='multi_modal_projector output',
            P2_T_VT='initial joint_model intermediates.vlm[:,0], after native scale_input',
            P3='initial joint_model residual endpoint when final norm disabled; actual native norm otherwise',
            native_prefix='all nonpadding VLM image/text positions including template/BOS',
            context_includes_proprio=False,context_detail='native VLM self attention; proprio attends to VLM, VLM does not attend to proprio',
            image_views=['cam_head','cam_left_wrist','cam_right_wrist'],
            input_protocol_difference='native three views, RoboDojo task template and separate proprio prefill',
            final_norm_enabled=bool(self.core.joint_model.config.mixture['vlm'].get('use_final_norm',False)))
        self.fast=None
        try:
            from transformers.convert_slow_tokenizer import convert_slow_tokenizer
            self.fast=convert_slow_tokenizer(adapter.processor.tokenizer.tokenizer)
        except Exception as exc:self.contract['task_span_conversion_error']=str(exc)

    def masks(self,batch,instructions):
        ids=batch['input_ids'];tokenizer=self.adapter.processor.tokenizer
        image=ids==tokenizer.image_token_index
        native=batch['attention_mask'].bool()
        self.masks_by_protocol={'native_prefix':{'V':image,'T':native&~image,'VT':native}}
        self.span_status=[]
        if self.fast is None:return
        task_masks=[];all_valid=True
        slow=tokenizer.tokenizer
        # CPU operations here are only tokenizer/string metadata alignment.
        for instruction in instructions:
            low=self.adapter.processor.augment_instruction({'task':instruction})
            prompt=f'{slow.bos_token}Task: {low}, '
            encoded=self.fast.encode(prompt,add_special_tokens=False)
            expected=slow(prompt,add_special_tokens=False)['input_ids']
            if encoded.ids!=expected:
                self.span_status.append('tokenizer_offset_ids_differ');all_valid=False;continue
            start=prompt.find(instruction);end=start+len(instruction)
            if start<0:
                self.span_status.append('instruction_span_not_found');all_valid=False;continue
            mask=[bool(a<end and b>start and b>a) for a,b in encoded.offsets]
            mask=(mask+[False]*tokenizer.max_text_tokens)[:tokenizer.max_text_tokens]
            expanded=mask[:1]+[False]*tokenizer.total_image_tokens+mask[1:]
            task_masks.append(expanded)
            self.span_status.append('actual_rendered_span_aligned')
        if all_valid:
            text=torch.tensor(task_masks,device=ids.device,dtype=torch.bool)&native&~image
            self.masks_by_protocol['image_task_span']={'V':image,'T':text,'VT':image|text}

    def store(self,name,hidden,kind):
        for protocol,masks in self.masks_by_protocol.items():
            value,diagnostics=pool(hidden,masks[kind])
            self.records[(name,protocol)]=(value,diagnostics)

    @contextmanager
    def capture(self,batch,instructions):
        self.records={};self.joint_captures=0;self.masks(batch,instructions)
        b=batch['input_ids'].shape[0]
        def vision(module,args,output):
            if ('P1-V','native_prefix') in self.records:return
            hidden=output.reshape(b,-1,output.shape[-1])
            mask=torch.ones(hidden.shape[:2],device=hidden.device,dtype=torch.bool)
            value,diag=pool(hidden,mask)
            for protocol in self.masks_by_protocol:self.records[('P1-V',protocol)]=(value,diag)
        def projector(module,args,output):
            if ('P2-V','native_prefix') in self.records:return
            hidden=output.reshape(b,-1,output.shape[-1])
            value,diag=pool(hidden,torch.ones(hidden.shape[:2],device=hidden.device,dtype=torch.bool))
            for protocol in self.masks_by_protocol:self.records[('P2-V',protocol)]=(value,diag)
        def before(module,args,kwargs):
            if 'vlm' in kwargs.get('embeds_all',{}) and self.joint_captures==0:
                kwargs=dict(kwargs,return_intermediate_layers=True)
                self.joint_captures+=1
                return args,kwargs
        def after(module,args,kwargs,output):
            if 'vlm' not in kwargs.get('embeds_all',{}) or not kwargs.get('return_intermediate_layers'):return
            hidden,cache,intermediate=output
            prefix=intermediate['vlm'][:,0]
            final=hidden['vlm'] if hidden['vlm'] is not None else intermediate['vlm'][:,-1]
            self.store('P2-T',prefix,'T');self.store('P2-VT',prefix,'VT')
            for name,kind in [('P3-V','V'),('P3-T','T'),('P3-VT','VT')]:self.store(name,final,kind)
            # The caller receives precisely its original two-element contract.
            return hidden,cache
        modules=[(self.core.vision_tower.vision_model.post_layernorm,vision),
                 (self.core.multi_modal_projector,projector)]
        modes=[(m,m.training) for m in self.adapter.policy.modules()]
        try:
            self.handles=[m.register_forward_hook(fn) for m,fn in modules]
            self.handles.append(self.core.joint_model.register_forward_pre_hook(before,with_kwargs=True))
            self.handles.append(self.core.joint_model.register_forward_hook(after,with_kwargs=True))
            yield self
        finally:
            for handle in self.handles:handle.remove()
            self.handles=[]
            for module,mode in modes:module.training=mode

    @torch.no_grad()
    def prefix(self,batch,instructions):
        from ..g0_eval_accel import split_native_method
        original,_euler,_source=split_native_method(self.core)
        with self.capture(batch,instructions),torch.autocast('cuda',dtype=torch.bfloat16):
            proprio=batch['proprio'];proprio=proprio.unsqueeze(1) if proprio.ndim==2 else proprio
            original(self.core,input_ids=batch['input_ids'],attention_mask=batch['attention_mask'],
                     pixel_values=batch['pixel_values'],proprios=proprio)
        return self.records


class PiReadout:
    """Actual parent Orbax->Torch backend, equivalent native prefill stages."""
    def __init__(self,adapter):
        self.adapter=adapter;self.core=adapter.policy
        self.pg=self.core.paligemma_with_expert.paligemma
        self.records={};self.handles=[]
        self.contract=dict(model_id=adapter.model_id,core_class=type(self.core).__name__,
            backend='robodojo_orbax_torch',backend_source='from PiBranch',
            mapping_variation='functional Torch equivalents of design JAX readouts; no new JAX policy backend',
            P1='PaliGemma vision_tower.vision_model.post_layernorm',P2_V='PaliGemma multi_modal_projector',
            P2_T_VT='language_model.layers[0] actual inputs',P3='language_model.norm output in initial KV prefill',
            context_includes_proprio=adapter.model_id==1,image_views=3,final_norm='native language model norm')

    @contextmanager
    def capture(self,batch,instructions):
        self.records={};self.visuals={'P1-V':[],'P2-V':[]};self.prefix_calls=0
        pi=batch['pi_batch'];self.lang_mask=pi.token_mask.bool();self.lang_tokens=pi.tokens
        self.task_span=None;self.span_status='exact_task_span_pending'
        # Sentencepiece task span is handled conservatively by exact token IDs.
        import sentencepiece as spm
        from ..pi import TOKENIZER
        codec=spm.SentencePieceProcessor(model_file=str(TOKENIZER))
        masks=[];success=[]
        for index,text in enumerate(instructions):
            cleaned=text.strip().replace('_',' ').replace('\n',' ')
            if self.adapter.model_id==1:
                # Full rendered prefix supplies the boundary-dependent pieces;
                # the future State values do not affect tokens in this span.
                rendered=f'Task: {cleaned}, State:'
                proto=codec.encode(rendered,return_type='proto')
                ids=[codec.bos_id()]+[piece.id for piece in proto.pieces]
                expected=torch.tensor(ids,device=pi.tokens.device,dtype=pi.tokens.dtype)
                row=pi.tokens[index];mask=torch.zeros_like(row,dtype=torch.bool)
                n=len(ids)
                if n<=row.shape[0]:
                    ok=(row[:n]==expected).all()
                    spans=[False]+[piece.begin<6+len(cleaned) and piece.end>6 for piece in proto.pieces]
                    mask[:n]=torch.tensor(spans,device=row.device,dtype=torch.bool)&ok
                    success.append(ok&mask.any())
                else:success.append(torch.zeros((),device=row.device,dtype=torch.bool))
                masks.append(mask)
                continue
            ids=codec.encode(cleaned)
            tokens=torch.tensor(ids,device=pi.tokens.device,dtype=pi.tokens.dtype)
            row=pi.tokens[index]
            mask=torch.zeros_like(row,dtype=torch.bool)
            if len(ids)>0 and len(ids)<=row.shape[0]:
                starts=(row.unfold(0,len(ids),1)==tokens).all(-1)
                positions=torch.arange(row.shape[0],device=row.device)
                hits=starts.nonzero().flatten()
                # Match count is tokenizer metadata; validity stays on GPU.
                candidate=(positions[:,None]>=hits[None,:])&(positions[:,None]<hits[None,:]+len(ids))
                mask=candidate.any(-1)&(starts.sum()==1)
                success.append(starts.sum()==1)
            else:success.append(torch.zeros((),device=row.device,dtype=torch.bool))
            masks.append(mask)
        if bool(torch.stack(success).all()):self.task_span=torch.stack(masks)
        self.span_status='exact_token_subsequence_verified' if self.task_span is not None else 'task_span_unresolved_native_prefix_retained'
        def image1(module,args,out):self.visuals['P1-V'].append(out.detach())
        def image2(module,args,out):self.visuals['P2-V'].append(out.detach())
        def first(module,args,kwargs):
            if self.prefix_calls:return
            hidden=kwargs.get('hidden_states',args[0] if args else None)
            self._store('P2-T',hidden,'T');self._store('P2-VT',hidden,'VT')
        def final(module,args,out):
            if self.prefix_calls:return
            if isinstance(out,tuple):out=out[0]
            for name,kind in [('P3-V','V'),('P3-T','T'),('P3-VT','VT')]:self._store(name,out,kind)
            self.prefix_calls+=1
        modules=[(self.pg.model.vision_tower.vision_model.post_layernorm,image1),
                 (self.pg.model.multi_modal_projector,image2),
                 (self.pg.language_model.norm,final)]
        modes=[(m,m.training) for m in self.core.modules()]
        try:
            self.handles=[m.register_forward_hook(fn) for m,fn in modules]
            self.handles.append(self.pg.language_model.layers[0].register_forward_pre_hook(first,with_kwargs=True))
            yield self
            for name,visuals in self.visuals.items():
                if len(visuals)!=len(pi.images):raise RuntimeError('PI camera tap count differs from actual observation')
                hidden=torch.cat(visuals,-2)
                image_masks=[]
                for valid,tensor in zip(pi.image_masks.values(),visuals):image_masks.append(valid[:,None].expand(tensor.shape[:2]))
                value,diag=pool(hidden,torch.cat(image_masks,-1))
                for protocol in ('native_prefix','image_task_span'):
                    if protocol=='image_task_span' and self.task_span is None:continue
                    self.records[(name,protocol)]=(value,diag)
        finally:
            for handle in self.handles:handle.remove()
            self.handles=[]
            for module,mode in modes:module.training=mode

    def _store(self,name,hidden,kind):
        b,length,_=hidden.shape;text_len=self.lang_mask.shape[-1];n_image=length-text_len
        if n_image<0:raise RuntimeError('PI prefill token layout mismatch')
        image=torch.ones((b,n_image),device=hidden.device,dtype=torch.bool)
        zeros=torch.zeros_like(image);textzeros=torch.zeros_like(self.lang_mask)
        native_masks={'V':torch.cat((image,textzeros),-1),
            'T':torch.cat((zeros,self.lang_mask),-1),'VT':torch.cat((image,self.lang_mask),-1)}
        mask=native_masks[kind]
        self.records[(name,'native_prefix')]=pool(hidden,mask)
        if self.task_span is not None:
            text=self.task_span&self.lang_mask
            masks={'V':native_masks['V'],'T':torch.cat((zeros,text),-1),'VT':torch.cat((image,text),-1)}
            self.records[(name,'image_task_span')]=pool(hidden,masks[kind])

    @torch.no_grad()
    def prefix(self,batch,instructions):
        with self.capture(batch,instructions),torch.autocast('cuda',dtype=torch.bfloat16):
            self.core.prepare_prefix_cache(self.adapter.runtime.observation(batch['pi_batch']),train=False)
        return self.records


class XVLAReadout:
    def __init__(self,adapter):
        self.adapter=adapter;self.core=adapter.policy;self.records={};self.handles=[]
        self.contract=dict(model_id=2,core_class=type(self.core).__name__,P1='vlm.image_proj_norm input',
            projection_state='after_linear_before_norm',P2_V='vlm.image_proj_norm output',
            P2_T_VT='BART encoder first layer actual input with native positions and input LN',
            P3='Florence2 BART encoder output; main VLM first view',context_includes_proprio=False,
            main_view='cam_head',auxiliary_views_excluded_from_P3=True,
            attention_mask='native all-one text attention retained; pooling excludes pad')

    @contextmanager
    def capture(self,batch,instructions):
        self.records={};self.prefix_calls=0;self.n_image=None
        self.text_mask=batch['input_ids']!=self.adapter.processor.tokenizer.pad_token_id
        self.task_mask=None
        encoded=self.adapter.processor.tokenizer(instructions,padding='max_length',max_length=batch['input_ids'].shape[-1],
            truncation=True,return_offsets_mapping=True,return_tensors='pt')
        if bool(torch.equal(encoded['input_ids'].to(batch['input_ids'].device),batch['input_ids'])):
            offsets=encoded['offset_mapping'].to(batch['input_ids'].device)
            self.task_mask=offsets[...,1]>offsets[...,0]
        def projected(module,args,out):
            if self.n_image is not None:return
            b=batch['input_ids'].shape[0]
            # Native image projection packs B*V, then main VLM selects view 0.
            raw=args[0].reshape(b,-1,args[0].shape[-2],args[0].shape[-1])[:,0]
            post=out.reshape(b,-1,out.shape[-2],out.shape[-1])[:,0]
            self.n_image=post.shape[-2]
            for name,hidden in [('P1-V',raw),('P2-V',post)]:
                value=pool(hidden,torch.ones(hidden.shape[:2],device=hidden.device,dtype=torch.bool))
                self.records[name,'native_prefix']=value
                if self.task_mask is not None:self.records[name,'image_task_span']=value
        def first(module,args,kwargs):
            hidden=kwargs.get('hidden_states',args[0] if args else None)
            self._store('P2-T',hidden,'T');self._store('P2-VT',hidden,'VT')
        def final(module,args,out):
            hidden=out.last_hidden_state if hasattr(out,'last_hidden_state') else out[0]
            for name,kind in [('P3-V','V'),('P3-T','T'),('P3-VT','VT')]:self._store(name,hidden,kind)
            self.prefix_calls+=1
        encoder=self.core.vlm.language_model.model.encoder
        modes=[(m,m.training) for m in self.core.modules()]
        try:
            self.handles=[self.core.vlm.image_proj_norm.register_forward_hook(projected),
                encoder.layers[0].register_forward_pre_hook(first,with_kwargs=True),encoder.register_forward_hook(final)]
            yield self
        finally:
            for handle in self.handles:handle.remove()
            self.handles=[]
            for module,mode in modes:module.training=mode

    def _store(self,name,hidden,kind):
        b=hidden.shape[0];n_image=hidden.shape[-2]-self.text_mask.shape[-1]
        if self.n_image!=n_image:raise RuntimeError('XVLA main-view/token layout mismatch')
        image=torch.ones((b,n_image),device=hidden.device,dtype=torch.bool)
        for protocol,text in [('native_prefix',self.text_mask),('image_task_span',self.task_mask)]:
            if text is None:continue
            zero=torch.zeros_like(image)
            masks={'V':torch.cat((image,torch.zeros_like(text)),-1),'T':torch.cat((zero,text),-1),'VT':torch.cat((image,text),-1)}
            self.records[name,protocol]=pool(hidden,masks[kind])

    @torch.no_grad()
    def prefix(self,batch,instructions):
        with self.capture(batch,instructions):
            self.core.forward_vlm(batch['input_ids'],batch['image_input'],batch['image_mask'])
        return self.records


def segmented_pool(hidden,counts,image_to_sample,batch_size):
    """Packed cameras/patches reduce by their true sample identities."""
    hidden=hidden.reshape(-1,hidden.shape[-1]).float()
    # Segmented reduction avoids nondeterministic atomic adds over packed patches.
    per_image=torch.segment_reduce(hidden,reduce='sum',lengths=counts)
    order=image_to_sample.argsort(stable=True)
    per_sample_images=torch.bincount(image_to_sample,minlength=batch_size)
    total=torch.segment_reduce(per_image[order],reduce='sum',lengths=per_sample_images)
    number=torch.segment_reduce(counts[order].float(),reduce='sum',lengths=per_sample_images)
    value=total/number.clamp_min(1)[:,None];norm=value.norm(dim=-1)
    return value,dict(token_count=number.int(),pre_L2_norm=norm,
        valid=(number>0)&(norm>0)&torch.isfinite(value).all(-1))


def exact_span_mask(input_ids,instructions,tokenizer,text_mask):
    masks=[];success=[]
    for row,text in zip(input_ids,instructions):
        ids=tokenizer(text,add_special_tokens=False)['input_ids']
        mask=torch.zeros_like(row,dtype=torch.bool)
        if len(ids)>0 and len(ids)<=row.shape[-1]:
            token=torch.tensor(ids,device=row.device,dtype=row.dtype)
            hits=(row.unfold(0,len(ids),1)==token).all(-1)
            starts=hits.nonzero().flatten()
            positions=torch.arange(row.shape[-1],device=row.device)
            mask=((positions[:,None]>=starts[None,:])&(positions[:,None]<starts[None,:]+len(ids))).any(-1)&(hits.sum()==1)
            success.append(hits.sum()==1)
        else:success.append(torch.zeros((),device=row.device,dtype=torch.bool))
        masks.append(mask)
    if bool(torch.stack(success).all()):return torch.stack(masks)&text_mask
    return None


class GrootReadout:
    def __init__(self,adapter):
        self.adapter=adapter;self.core=adapter.policy;self.backbone=self.core.backbone
        self.model=self.backbone.model;self.records={};self.handles=[]
        self.contract=dict(model_id=5,core_class=type(self.core).__name__,
            language_layers=len(self.model.language_model.layers),select_layer=self.backbone.select_layer,
            P1='Qwen3 visual.merger.norm output',P2_V='Qwen3 visual.merger output',
            P2_T_VT='retained language_model.layers[0] actual input',
            P3='backbone_features immediately on backbone return, before action-head vlln/self-attention',
            DeepStack='native unchanged',context_includes_proprio=False,packed_order='sample, then head/left/right camera')

    @contextmanager
    def capture(self,batch,instructions):
        import re
        self.records={};self.prefix_calls=0
        if len(batch['groups'])!=1:raise ValueError('Groot capture scope requires a single actual native batch')
        inputs=batch['groups'][0]['inputs'];b=inputs['input_ids'].shape[0]
        grid=inputs['image_grid_thw'];counts=grid.prod(-1)
        image_id=torch.arange(grid.shape[0],device=grid.device)//3
        merger=self.model.visual.merger;merge=self.model.visual.spatial_merge_size
        text=inputs['attention_mask'].bool()&(inputs['input_ids']!=self.model.config.image_token_id)
        image=inputs['attention_mask'].bool()&~text
        self.masks={'native_prefix':{'V':image,'T':text,'VT':inputs['attention_mask'].bool()}}
        cleaned=[re.sub(r'[^\w\s]','',text.lower()) for text in instructions]
        span=exact_span_mask(inputs['input_ids'],cleaned,self.adapter.processor.tokenizer,text)
        if span is not None:self.masks['image_task_span']={'V':image,'T':span,'VT':image|span}
        def vision1(module,args,out):
            c=counts//(merge*merge) if getattr(merger,'use_postshuffle_norm',False) else counts
            value=segmented_pool(out,c,image_id,b)
            for protocol in self.masks:self.records['P1-V',protocol]=value
        def vision2(module,args,out):
            value=segmented_pool(out,counts//(merge*merge),image_id,b)
            for protocol in self.masks:self.records['P2-V',protocol]=value
        def first(module,args,kwargs):
            hidden=kwargs.get('hidden_states',args[0] if args else None)
            self._store('P2-T',hidden,'T');self._store('P2-VT',hidden,'VT')
        def last(module,args,out):
            hidden=out['backbone_features']
            for name,kind in [('P3-V','V'),('P3-T','T'),('P3-VT','VT')]:self._store(name,hidden,kind)
            self.prefix_calls+=1
        modes=[(m,m.training) for m in self.core.modules()]
        try:
            self.handles=[merger.norm.register_forward_hook(vision1),merger.register_forward_hook(vision2),
                self.model.language_model.layers[0].register_forward_pre_hook(first,with_kwargs=True),
                self.backbone.register_forward_hook(last)]
            yield self
        finally:
            for handle in self.handles:handle.remove()
            self.handles=[]
            for module,mode in modes:module.training=mode

    def _store(self,name,hidden,kind):
        for protocol,masks in self.masks.items():self.records[name,protocol]=pool(hidden,masks[kind])

    @torch.no_grad()
    def prefix(self,batch,instructions):
        from transformers.feature_extraction_utils import BatchFeature
        with self.capture(batch,instructions):self.backbone(BatchFeature(data=batch['groups'][0]['inputs']))
        return self.records


class G05Readout:
    def __init__(self,adapter):
        self.adapter=adapter;self.core=adapter.policy.model;self.records={};self.handles=[]
        if type(self.core).__name__!='G05ModelQwen35':
            raise ValueError('G0.5 actual loaded class requires explicit functional mapper: '+type(self.core).__name__)
        self.contract=dict(model_id=11,core_class=type(self.core).__name__,actual_config_verified=True,
            P1='Qwen3.5 vision_tower.merger.norm output',P2_V='vision_tower.merger output',
            P2_T_VT='initial vlm actual inputs_embeds after native proprio scatter',
            P3='initial vlm returned hidden after native norm, before AR/FM decode',
            context_includes_proprio=True,token_types={'padding':0,'image':1,'proprio':2,'action':3,'text':4,'CoT':5,'generated_text':6},
            pooled_prefix_types=[1,2,4],packed_vision_order='camera-major then sample',decoding='fixed FM branch')

    @contextmanager
    def capture(self,batch,instructions):
        self.records={};self.prefix_calls=0;self.grid=None
        # Supply a native-size zero stub so the codec advances RNG consistently during context-only serving.
        if getattr(self,'observation_only_samples',True):
            samples=[]
            for sample in batch['samples']:
                sample=dict(sample)
                if 'action' in sample:
                    action=dict(sample['action']);value=action['value']
                    action['value']=value.new_zeros((self.adapter.horizon,*value.shape[1:]))
                    sample['action']=action
                samples.append(sample)
            batch['samples']=samples
        ids,types=self.adapter.policy.processor.encode_inference(batch['samples'],device='cuda:0',mode='ar',training=False)
        native=(types==1)|(types==2)|(types==4);image=types==1;text=types==4
        self.masks={'native_prefix':{'V':image,'T':text,'VT':native}}
        span=exact_span_mask(ids,instructions,self.adapter.policy.processor.tokenizer,text)
        if span is not None:self.masks['image_task_span']={'V':image,'T':span,'VT':image|span}
        b=ids.shape[0];merger=self.core.vision_tower.merger;merge=self.core.vision_tower.spatial_merge_size
        def visual_before(module,args,kwargs):
            grid=kwargs.get('grid_thw',args[1] if len(args)>1 else None)
            if grid is None:raise ValueError('actual Qwen3.5 vision grid missing')
            self.grid=grid
        def vision1(module,args,out):
            if ('P1-V','native_prefix') in self.records:return
            counts=self.grid.prod(-1)
            if getattr(merger,'use_postshuffle_norm',False):counts=counts//(merge*merge)
            sample=torch.arange(self.grid.shape[0],device=self.grid.device)%b
            value=segmented_pool(out,counts,sample,b)
            for protocol in self.masks:self.records['P1-V',protocol]=value
        def vision2(module,args,out):
            if ('P2-V','native_prefix') in self.records:return
            sample=torch.arange(self.grid.shape[0],device=self.grid.device)%b
            value=segmented_pool(out,self.grid.prod(-1)//(merge*merge),sample,b)
            for protocol in self.masks:self.records['P2-V',protocol]=value
        def first(module,args,kwargs):
            if self.prefix_calls:return
            hidden=kwargs.get('inputs_embeds',args[0] if args else None)
            self._store('P2-T',hidden,'T');self._store('P2-VT',hidden,'VT')
        def final(module,args,out):
            if self.prefix_calls:return
            hidden=out[0] if isinstance(out,tuple) else out
            for name,kind in [('P3-V','V'),('P3-T','T'),('P3-VT','VT')]:self._store(name,hidden,kind)
            self.prefix_calls+=1
        modes=[(m,m.training) for m in self.adapter.policy.modules()]
        try:
            self.handles=[self.core.vision_tower.register_forward_pre_hook(visual_before,with_kwargs=True),
                merger.norm.register_forward_hook(vision1),merger.register_forward_hook(vision2),
                self.core.vlm.register_forward_pre_hook(first,with_kwargs=True),self.core.vlm.register_forward_hook(final)]
            yield self
        finally:
            for handle in self.handles:handle.remove()
            self.handles=[]
            for module,mode in modes:module.training=mode

    def _store(self,name,hidden,kind):
        for protocol,masks in self.masks.items():self.records[name,protocol]=pool(hidden,masks[kind])

    @torch.no_grad()
    def prefix(self,batch,instructions):
        with self.capture(batch,instructions),torch.autocast('cuda',dtype=torch.bfloat16):
            self.adapter.policy.prefill(batch['samples'],batch['pixel_values'])
        return self.records
