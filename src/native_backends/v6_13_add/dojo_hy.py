"""Author Hy-UMI base, original Dojo six-frame MEM and dual-EEF protocol."""
from contextlib import contextmanager
import copy
import importlib.machinery
import json
import sys
import types
import torch
from . import ROOT,TMP_ROOT
from .dojo_history import MultiViewHistory

CODE=TMP_ROOT/'dojo/hy_upstream'
BASE=TMP_ROOT/'assets/hy_umi'
NORM=TMP_ROOT/'dojo/hy_stats/norm_stats.pkl'


def attention_backend():
    """Unchanged packed segments/causal masks using Torch SDPA math."""
    audit=[]
    try:
        import flash_attn
        return audit,'installed native FlashAttention'
    except ImportError:pass
    def dense(q,k,v,dropout_p=0.,softmax_scale=None,causal=False,window_size=(-1,-1),**kwargs):
        if dropout_p or window_size!=(-1,-1) or kwargs.get('softcap',0.) or kwargs.get('alibi_slopes') is not None:
            raise RuntimeError('unplanned native Hy attention option')
        qb,kb,vb=(x.transpose(1,2) for x in (q,k,v));nq,nk=q.shape[1],k.shape[1]
        mask=None
        if causal:mask=torch.arange(nk,device=q.device)[None,:]<=torch.arange(nq,device=q.device)[:,None]+nk-nq
        result=torch.nn.functional.scaled_dot_product_attention(qb,kb,vb,attn_mask=mask,dropout_p=0.,scale=softmax_scale,enable_gqa=qb.shape[1]!=kb.shape[1])
        if len(audit)<8:
            qi=torch.tensor(sorted({0,nq//2,nq-1}),device=q.device);hi=torch.tensor(sorted({0,qb.shape[1]-1}),device=q.device)
            ratio=qb.shape[1]//kb.shape[1];qr=qb.index_select(1,hi).index_select(2,qi).double();kr=kb.index_select(1,hi//ratio).double();vr=vb.index_select(1,hi//ratio).double()
            logits=(qr @ kr.transpose(-1,-2))*(softmax_scale if softmax_scale is not None else qb.shape[-1]**-.5)
            if mask is not None:logits=logits.masked_fill(~mask.index_select(0,qi),float('-inf'))
            reference=logits.softmax(-1)@vr;actual=result.index_select(1,hi).index_select(2,qi).double();error=actual-reference
            audit.append(dict(q_shape=list(q.shape),k_shape=list(k.shape),causal=causal,query_indices=qi.tolist(),head_indices=hi.tolist(),
                reference='actual native operands CUDA FP64 qk/softmax/v',max_abs=float(error.abs().max()),relative_l2=float(error.norm()/reference.norm().clamp_min(1e-30))))
        return result.transpose(1,2)
    def packed(q,k,v,cu_seqlens_q,cu_seqlens_k,max_seqlen_q,max_seqlen_k,dropout_p=0.,softmax_scale=None,causal=False,**kwargs):
        qs=cu_seqlens_q.tolist();ks=cu_seqlens_k.tolist()
        return torch.cat([dense(q[a:b][None],k[c:d][None],v[c:d][None],dropout_p=dropout_p,softmax_scale=softmax_scale,causal=causal,**kwargs)[0]
            for (a,b),(c,d) in zip(zip(qs,qs[1:]),zip(ks,ks[1:]))],0)
    module=types.ModuleType('flash_attn');module.__spec__=importlib.machinery.ModuleSpec('flash_attn',loader=None)
    module.flash_attn_func=dense;module.flash_attn_varlen_func=packed;module.__version__='SDPA native-equation backend'
    sys.modules['flash_attn']=module
    return audit,'exact packed lengths and bottom-right causal mask via original-precision Torch SDPA'


def imports():
    # Original transformers eager model code is reused read-only.
    sys.path[:0]=[str(TMP_ROOT/'envs/hy'),str(CODE)]
    import transformers
    audit,backend=attention_backend()
    from hy_vla import HyVLA,HyVLAConfig
    from robodojo_eval import policy_wrapper,deploy_policy
    return HyVLA,HyVLAConfig,policy_wrapper,deploy_policy,audit,backend


class Capture:
    def __init__(self,owner):
        self.owner=owner;self.horizon=25;self.nodes=[];self.noises=[];self.layers=owner.policy.model.dual_tower.expert.model.layers
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.x=None;self.t=None;self.H=None
        model=self.owner.policy.model;sample=model.sample_noise;step=model.denoise_step
        def noise(*a,**kw):
            value=sample(*a,**kw);self.noises=[value.detach().clone()];return value
        def denoise(state,prefix_pad_masks,past_key_values,x_t,timestep):
            self.x=x_t.detach().clone();self.t=timestep.detach().clone()
            return step(state,prefix_pad_masks,past_key_values,x_t,timestep)
        def before(module,args):self.H=args[0].detach().clone()
        def after(module,args,value):
            self.nodes.append(dict(H=self.H,Y=value.detach().clone(),x=self.x,t=self.t,layer='main_H'))
        model.sample_noise=noise;model.denoise_step=denoise
        pre=model.action_out_proj.register_forward_pre_hook(before);post=model.action_out_proj.register_forward_hook(after)
        try:yield
        finally:pre.remove();post.remove();model.sample_noise=sample;model.denoise_step=step


class Native:
    prefix_without_wrapper_safe=True
    def __init__(self,mid=50,bench='robodojo',board=None):
        if mid!=50 or bench!='robodojo' or board is not None:raise ValueError('Hy50 Dojo required')
        Hy,Config,wrapper,deploy,audit,backend=imports()
        import safetensors.torch as st
        torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        original_config=Config.from_pretrained.__func__;original_load=st.load_model;loaded=[]
        @classmethod
        def configured(cls,*args,**kwargs):
            config=original_config(cls,*args,**kwargs)
            # Exact target training-start config from train.py + Dojo YAML.
            config.n_action_steps=25;config.chunk_size=25;config.use_video_encoder=True
            config.visual_segment_isolation=False
            return config
        def strict(module,filename,**kwargs):
            # Checkpoint omits the unused expert.lm_head; permit its absence and trap any call to it.
            kwargs['strict']=False;result=original_load(module,filename,**kwargs)
            allowed={'model.dual_tower.expert.lm_head.weight'}
            loaded.append(dict(path=str(filename),strict_native_inference_path=True,author_default_strict=False,
                missing=list(result[0]),unexpected=list(result[1]),allowed_unused_language_output_keys=sorted(allowed)))
            if set(result[0])-allowed or result[1]:raise RuntimeError('Hy native inference-path base restore mismatch')
            return result
        Config.from_pretrained=configured;st.load_model=strict
        try:
            self.wrapper=wrapper.HyVLARoboDojoPolicyWrapper(str(BASE),str(NORM),blend_mode='rel_only',with_absolute=False,
                exc_action_size=10,exc_action_interval=1,history_cadence='chunk',img_history_size=6,img_history_interval=20,
                weight_dtype=torch.bfloat16,umi_coord_frame=True,umi_gripper_space=False)
        finally:Config.from_pretrained=classmethod(original_config);st.load_model=original_load
        self.policy=self.wrapper.policy.eval().requires_grad_(False);self.model=self.policy;self.adapter=self
        def unused_language_head(module,args):raise RuntimeError('unloaded original expert vocabulary head unexpectedly entered action inference')
        self._unused_head_guard=self.policy.model.dual_tower.expert.lm_head.register_forward_pre_hook(unused_language_head)
        self.mid=mid;self.bench=self.benchmark=bench;self.checkpoint=str(BASE/'model.safetensors');self.init_path=BASE
        self.init_scope='action_pretrained_base; all original Hy-UMI native VLM/action inference parameters restored; author checkpoint omits only unused expert vocabulary head, native seed42 retained and guarded against forward use; exact author Dojo H25/six-frame zero-new-parameter MEM; original UMI dual-EEF and disjoint R0 normalization'
        self.hidden=Capture(self);self.history=MultiViewHistory('hy50',shared_selected_ring=True);self.deploy=deploy
        self._prepared_key=None;self._prefix_key=None;self._prefix={};self.attention_audit=audit;self._frozen_history_before_append=None
        self.contract=dict(model_id=mid,benchmark=bench,base_stage='action_pretrained_base',native_horizon=25,native_action_channels=32,
            physical_action_channels=20,effective_channels=list(range(20)),padding_channels=list(range(20,32)),H_width=1024,
            H_module='model.action_out_proj input',H_position='complete native action-expert decoder norm output, final25action slots before original affine32',
            NFE=10,prediction_type='flow_derivative',time_direction='noise1_to_clean0',alpha='1-t',sigma='t',U_formula='x-t*Y',
            complete_Q='actual original FP32 CUDA sample_noise[1,25,32], every horizon slot and channel',
            source_revision='af57e7507ec5964b52fdf6296741e553cbcd3288',source_weight_revision='3f53d1f8d2bc587c523cfdc9f1041ceee42c2524',
            source_checkpoint='tencent/Hy-Embodied-0.5-VLA-UMI/model.safetensors',requires_history=False,
            history='actual current and5past three-camera frames at f-100,f-80,f-60,f-40,f-20,f; source-frame units; author chunk-cadence20action-step interval with10action execution; invalid early slots zeroed by original wrapper',
            normalization='exact author scripts/compute_norm_robodojo.py recipe over frozen68episode/34task disjoint R0; sample std, original UMI coordinate frame and20Ddual-EEF RT',
            image='original Dojo RGB full3camera input and native224square padding; original six-frame zero-new-parameter MEM patch',
            native_precision='author BF16 model; original FP32 complete Gaussian and Euler state',attention_backend=backend,
            input='original source WXYZ dual pose7+gripper16 → native UMI xyzw → xyz+first2rotation-matrix rows+gripper20; native state padded32',
            training_start_config='author train.py + config/dataset/robodojo_hdf5.yaml: H25,use_video_encoder=true,visual_segment_isolation=false; pretrainedVLM/action tensors retained unchanged',
            unused_original_module='expert.lm_head vocabulary projection omitted by public checkpoint and original strict=False loader; seed42 native initialization retained, unused during action inference (guarded against calls)',
            frozen_prefix_cache='capture-only complete native embed_prefix and input-only dual-tower prefill outputs by full O; full forward recomputes original functions',target_weights_loaded=False)
        

    def prepare(self,item):
        key=item['metadata']['observation_id']
        if key==self._prepared_key:return
        meta=item['metadata'];f=int(meta['source_frame']);ee=item['states']['ee'].detach().cpu().float()
        vision={cam:dict(color=item['decoded_images'][cam].detach().cpu().permute(1,2,0).contiguous().numpy()) for cam in self.history.cameras}
        state=dict(left_ee_pose=ee[:7].numpy(),left_ee_joint_state=ee[7:8].numpy(),right_ee_pose=ee[8:15].numpy(),right_ee_joint_state=ee[15:16].numpy())
        batch=self.deploy.encode_obs(dict(vision=vision,state=state),str(meta['instruction']))
        indices=[f-20*j for j in range(5,-1,-1)];past=self.history(item,[j for j in indices if 0<=j<f])
        step=f//10;names=('top_head','hand_left','hand_right');buffers=(self.wrapper._top_imgs_by_env,self.wrapper._left_imgs_by_env,self.wrapper._right_imgs_by_env)
        frozen=[]
        for camera,name,container in zip(self.history.cameras,names,buffers):
            current=batch['raw_images.'+name];buf=[current]*(step+1)
            for j in range(6):
                slot=step-2*j;frame=f-20*j
                if slot>=0 and frame>=0:buf[slot]=current if j==0 else past[frame][camera].permute(1,2,0).contiguous().numpy()
            # The original chunk-cadence sampler appends the current frame
            # immediately before encoding. Freeze the preceding buffer and
            # restore it for every Q/full proof, so native append happens once.
            frozen.append(buf[:-1]);container[0]=list(buf[:-1])
        self._frozen_history_before_append=frozen
        self.wrapper._obs_by_env[0]=batch;self._prepared_key=key

    @contextmanager
    def frozen_prefix(self,item,enabled):
        if not enabled:yield;return
        key=item['metadata']['observation_id']
        if key!=self._prefix_key:self._prefix_key=key;self._prefix={}
        model=self.policy.model;original_embed=model.embed_prefix;original_forward=model.dual_tower.forward
        def embed(*args,**kwargs):
            if 'embed' not in self._prefix:self._prefix['embed']=original_embed(*args,**kwargs)
            return self._prefix['embed']
        def forward(*args,**kwargs):
            if kwargs.get('fill_kv_cache'):
                if 'forward' not in self._prefix:self._prefix['forward']=original_forward(*args,**kwargs)
                return self._prefix['forward']
            return original_forward(*args,**kwargs)
        model.embed_prefix=embed;model.dual_tower.forward=forward
        try:yield
        finally:model.embed_prefix=original_embed;model.dual_tower.forward=original_forward

    def run(self,item,seed,capture=True):
        self.prepare(item);torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
        buffers=(self.wrapper._top_imgs_by_env,self.wrapper._left_imgs_by_env,self.wrapper._right_imgs_by_env)
        for container,frozen in zip(buffers,self._frozen_history_before_append):container[0]=list(frozen)
        with torch.no_grad(),self.frozen_prefix(item,capture):
            if capture:
                with self.hidden.capture():value=self.wrapper._infer_chunk_wxyz(0)
            else:value=self.wrapper._infer_chunk_wxyz(0)
        self.last_native_output=torch.from_numpy(value).cuda().clone()
        if self.attention_audit:pass
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)
