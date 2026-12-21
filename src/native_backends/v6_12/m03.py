"""Full native MolmoAct2 and the published RoboDojo continuous-action contract.

The original 32-dimensional base expert is retained.  The published target
requests 25 steps and fourteen physical dimensions; its padding mask is also
used for the original flow-matching objective.
"""
from __future__ import annotations
import contextlib,importlib,json,math,os,sys,time
from pathlib import Path
import torch
import torch.nn.functional as F
from .common import DATA,DELIVERY,ROOT,pq
from .lora import LinearLowRank

BASE=DATA/'models/v6_0/molmoact2_base'
OVERLAY=DATA/'envs/xvla_py312_overlay_55'
OFFICIAL=DATA/'repos/molmoact-official/experiments/olmo/models/molmoact2/molmoact2.py'


def native_imports(eval_root):
    os.environ.update(USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false')
    if str(OVERLAY) not in sys.path:sys.path.insert(0,str(OVERLAY))
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from transformers import AutoProcessor
    Config=get_class_from_dynamic_module('configuration_molmoact2.MolmoAct2Config',str(eval_root),local_files_only=True)
    Model=get_class_from_dynamic_module('modeling_molmoact2.MolmoAct2ForConditionalGeneration',str(eval_root),local_files_only=True)
    return Config,Model,AutoProcessor,importlib.import_module(Model.__module__)


def target_stats():
    payload=json.loads((DELIVERY/'molmo_frozen_control_norm_stats_json.json').read_text())
    document=payload.get('document',payload)
    if isinstance(document,str):document=json.loads(document)
    assert document['norm_mode']=='q01_q99'
    metadata=document['metadata_by_tag']['robodojo']
    assert metadata['action_representation']=='absolute' and metadata['action_dim']==14
    assert metadata['action_horizon']==25 and metadata['n_action_steps']==25
    assert metadata['camera_keys']==['observation.images.cam_high','observation.images.cam_left_wrist','observation.images.cam_right_wrist']
    return document


def construct(origin,eval_root,*,device='meta'):
    Config,Model,Processor,native=native_imports(eval_root)
    path=BASE if origin=='base' else Path(eval_root)
    config=Config.from_pretrained(path,local_files_only=True)
    assert config.add_action_expert and config.state_format=='discrete'
    assert not config.enable_depth_reasoning and not config.action_expert_depth_gate
    assert (config.max_action_dim,config.max_action_horizon)==((32,30) if origin=='base' else (14,25))
    config._attn_implementation='sdpa';config.text_config._attn_implementation='sdpa'
    config.vit_config._attn_implementation='sdpa'
    if device=='meta':
        with torch.device('meta'):model=Model(config)
        loading={}
    else:
        tick=time.monotonic()
        # Construct on meta device, then load original shards directly to CUDA BF16.
        with torch.device('meta'):model=Model(config)
        print(json.dumps(dict(phase='molmo_meta_constructed',origin=origin,seconds=time.monotonic()-tick)),flush=True)
        from safetensors.torch import load_file
        expected=set(model.state_dict());loaded=set()
        index=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        for shard in sorted(set(index.values())):
            source=load_file(str(path/shard),device=device)
            assert not loaded&set(source) and set(source)<=expected
            values={name:value.to(dtype=torch.bfloat16) for name,value in source.items()}
            result=model.load_state_dict(values,strict=False,assign=True)
            assert not result.unexpected_keys
            loaded.update(values);del source,values
        assert loaded==expected,(sorted(expected-loaded),sorted(loaded-expected))
        for name,buffer in list(model.named_buffers()):
            if not buffer.is_meta:continue
            assert buffer.numel()==0 and name.endswith(('_pos_sin_cache','_pos_cos_cache')),name
            parent,_,leaf=name.rpartition('.')
            owner=model.get_submodule(parent) if parent else model
            setattr(owner,leaf,torch.empty(buffer.shape,device=device,dtype=buffer.dtype))
        for module in model.modules():
            if hasattr(module,'original_inv_freq'):module.original_inv_freq=module.inv_freq
        assert not any(p.is_meta for p in model.parameters()) and not any(b.is_meta for b in model.buffers())
        loading=dict(missing_keys=[],unexpected_keys=[],mismatched_keys=[],error_msgs=[],
            strict_full_tensor_count=len(loaded),load_path='native meta construction, immutable full shards direct CUDA BF16, assign=True; no discarded backbone random initialization')
        print(json.dumps(dict(phase='molmo_native_device_restored',origin=origin,seconds=time.monotonic()-tick)),flush=True)
    model.eval();model._molmoact2_robot_stats=native._RobotStats(target_stats())
    model.model.action_cuda_graph_manager.set_enabled(False)
    model.depth_decode_cuda_graph_manager.set_enabled(False)
    install_native_batch_mask_compatibility(model)
    # These two checkpoints have different tokenizer vocabularies and native
    # setup/control-token IDs. Keep the matching original processor for each
    # immutable checkpoint; the physical target statistics stay shared.
    processor=Processor.from_pretrained(path,local_files_only=True,trust_remote_code=True)
    return model,config,processor,native,path,loading


def install_native_batch_mask_compatibility(model):
    """Stack original single-example masks for the native batch-size-one bug.

    The published implementation creates its writable causal mask with a
    leading size one. Its in-place image-attention union cannot broadcast to
    B>1. All values below are calculated by that original source function;
    deployment B1 still calls it directly, and cached decoding is untouched.
    """
    original=model.model._build_native_attention_bias
    def native_batch_mask(**kwargs):
        batch=kwargs['inputs_embeds'].shape[0]
        if batch==1:return original(**kwargs)
        assert kwargs['past_key_values'] is None,'batched compatibility is prefill-only'
        results=[]
        for index in range(batch):
            one={name:(value[index:index+1] if torch.is_tensor(value) and name in ('inputs_embeds','attention_mask','token_type_ids') else value)
                for name,value in kwargs.items()}
            results.append(original(**one))
        return torch.cat(results,dim=0)
    model.model._build_native_attention_bias=native_batch_mask


def install_adaptation(model):
    original=list(model.parameters())
    model.requires_grad_(False);installed=[]
    expert=model.model.action_expert
    for name,child in list(expert.named_modules()):
        if type(child) is not torch.nn.Linear:continue
        parent,_,leaf=name.rpartition('.')
        owner=expert.get_submodule(parent) if parent else expert
        setattr(owner,leaf,LinearLowRank(child,rank=8,alpha=16));installed.append(name)
    assert installed
    return original,dict(rank=8,alpha=16,zero_output=True,modules=installed,
        native_head_retained=True,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        frozen_native_dtype='BF16; original published operand dtype',
        loss_source=str(OFFICIAL)+'::_compute_flow_matching_loss',
        normalization='published robodojo q01_q99; absolute joint14; original gripper mask retained')


def original_base_reference(policy):
    """The base's own published class, sharing immutable restored storage.

    Shares restored storage without allocating a second copy.
    """
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    Config=get_class_from_dynamic_module('configuration_molmoact2.MolmoAct2Config',str(BASE),local_files_only=True)
    Model=get_class_from_dynamic_module('modeling_molmoact2.MolmoAct2ForConditionalGeneration',str(BASE),local_files_only=True)
    config=Config.from_pretrained(BASE,local_files_only=True)
    config._attn_implementation='sdpa';config.text_config._attn_implementation='sdpa';config.vit_config._attn_implementation='sdpa'
    with torch.device('meta'):reference=Model(config)
    reference.load_state_dict(policy.state_dict(),strict=True,assign=True)
    buffers=dict(policy.named_buffers())
    for name,buffer in list(reference.named_buffers()):
        assert name in buffers and (buffer.shape==buffers[name].shape or name.endswith(('_pos_sin_cache','_pos_cos_cache'))),(name,buffer.shape)
        parent,_,leaf=name.rpartition('.')
        owner=reference.get_submodule(parent) if parent else reference
        setattr(owner,leaf,buffers[name])
    for module in reference.modules():
        if hasattr(module,'original_inv_freq'):module.original_inv_freq=module.inv_freq
    native=importlib.import_module(Model.__module__)
    reference._molmoact2_robot_stats=native._RobotStats(target_stats())
    reference.model.action_cuda_graph_manager.set_enabled(False)
    reference.depth_decode_cuda_graph_manager.set_enabled(False)
    reference.eval()
    return reference


class MolmoConfig:
    optimizer_grad_clip_norm=1.
    def get_optimizer_preset(self):
        class Preset:
            def build(self,parameters):
                return torch.optim.AdamW(list(parameters),lr=5e-5,betas=(.9,.95),eps=1e-6,weight_decay=0.,fused=True)
        return Preset()
    def get_scheduler_preset(self):
        from .pi import PiConfig
        return PiConfig().get_scheduler_preset()


class MolmoBranch:
    def __init__(self,origin,eval_root,microbatch=8,install=True,enable_eval_graph=False):
        assert origin in ('base','eval') and microbatch in (1,2,4,8)
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.policy,self.native_config,self.processor,self.native,self.init_path,self.loading=construct(origin,eval_root,device='cuda:0')
        self.origin=origin;self.microbatch=microbatch;self.config=MolmoConfig()
        self.eval_graph_enabled=bool(enable_eval_graph);self.eval_graph=None;self.eval_graph_profile=None
        self.runtime_cache_reservation_bytes=(256<<20) if self.eval_graph_enabled else 0
        self._eval_graph_runtime_recorded=False;self._eval_graph_fallback_recorded=False
        self.horizon=25;self.action_width=14;self.action_mode='joint';self.action_contract_id='arx_x5_joint14_25Hz_physical'
        self.native_head_horizon=25;self.native_action_width=int(self.native_config.max_action_dim)
        self.native_action_contract_id=f'molmoact2_continuous_native_h25_d{self.native_action_width}_normalized_absolute_robodojo'
        self.native_dimension_mask=[True]*14+[False]*(self.native_action_width-14)
        self.origin_asset_id='m03_base' if origin=='base' else pq.read_table(DELIVERY/'manifest.parquet/eval_allowlist_m03.parquet').to_pylist()[0]['origin_asset_id']
        self.stats=target_stats()['metadata_by_tag']['robodojo']
        self.statistics={}
        for name in ('state','action'):
            s=self.stats[name+'_stats'];low=torch.tensor(s['q01'],device='cuda',dtype=torch.float32)
            high=torch.tensor(s['q99'],device='cuda',dtype=torch.float32)
            mask=torch.tensor(s.get('mask',[True]*14),device='cuda',dtype=torch.bool)
            zeros=torch.tensor(s['min'],device='cuda')==torch.tensor(s['max'],device='cuda')
            self.statistics[name]=(low,high,mask,zeros)
        self.original_native_parameters=list(self.policy.parameters())
        if install:self.install()
        pass

    def install(self):
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.original_native_parameters,adaptation=install_adaptation(self.policy)
        self.trainable={n:p for n,p in self.policy.named_parameters() if p.requires_grad}
        self.snapshot={n:p.detach().cpu().clone().pin_memory() for n,p in self.trainable.items()}
        self.trainable_snapshot_bytes=sum(t.numel()*t.element_size() for t in self.snapshot.values())
        self.optimizer=self.config.get_optimizer_preset().build(self.trainable.values())
        self.scheduler=self.config.get_scheduler_preset().build(self.optimizer,512)
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.initialization=dict(microbatch=self.microbatch,windows_per_update=8,updates=512,
            seed=2026,native_loading=self.loading,adaptation=adaptation,base_native_capacity=dict(dim=32,horizon=30),
            eval_native_capacity=dict(dim=14,horizon=25),requested_native_horizon=25,
            base_unused_dimensions='native action_dim_is_pad, noise/interpolant/velocity/output zero-masked',
            comparison_scope='weight_plus_preprocessing; per-origin published tokenizer/processor; fixed target stats shared; native original heads and vocabulary retained',
            optimizer=dict(lr=5e-5,betas=[.9,.95],eps=1e-6,weight_decay=0,clip=1.,warmup=32,decay_updates=512),
            native_train_loss='Beta(1,1.5), t=.001+.999*beta; FP32 noise and action; x_t=(1-t)*noise+t*action; target=action-noise; native continuous expert; native dimension-valid mean MSE',
            native_training_loss_source=str(OFFICIAL),dtype='native entire BF16; only new low-rank parameters FP32',
            augmentation='published MolmoAct2Processor deterministic images; no additional augmentation',
            batch_mask_compatibility='published native function evaluated independently per example, masks concatenated; fixes B1 in-place image-mask broadcasting for B>1; original B1 unchanged',
            native_flag_compatibility='under no_grad preserve published requires_grad flags to retain ATen 4D KV linear should_fold path')
        self.clear_cache()

    def clear_cache(self):
        expert=self.policy.model.action_expert
        expert._modulation_cache_key=None;expert._modulation_cache_value=None

    @contextlib.contextmanager
    def published_no_grad(self):
        # Deployment constructs trainable parameters and then uses no_grad.
        # ATen still consults this flag when choosing its 4D linear kernel.
        flags=[p.requires_grad for p in self.original_native_parameters]
        for p in self.original_native_parameters:p.requires_grad_(True)
        try:
            with torch.no_grad():yield
        finally:
            for p,flag in zip(self.original_native_parameters,flags):p.requires_grad_(flag)

    def normalize(self,value,name):
        lo,hi,mask,zero=self.statistics[name]
        value=value.float();normal=(2*(value-lo)/(hi-lo).clamp_min(1e-6)-1).clamp(-1,1)
        normal=torch.where(mask,normal,value)
        return torch.where(zero,torch.zeros_like(normal),normal)

    def decode(self,value):
        lo,hi,mask,_=self.statistics['action'];value=value[...,:14].float().clamp(-1,1)
        return torch.where(mask,(value+1)*(hi-lo)/2+lo,value)

    def text(self,sample):
        state=self.normalize(sample['states']['joint'].cuda(),'state')
        ids=torch.round((torch.nan_to_num(state,nan=0,posinf=1,neginf=-1).clamp(-1,1)+1)/2*(self.native_config.num_state_tokens-1)).long().tolist()
        discrete='<state_start>'+''.join(f'<state_{i}>' for i in ids)+'<state_end>'
        return self.native._build_robot_text(task=self.native._normalize_question_text(sample['metadata']['instruction']),style='robot_action',
            discrete_state_string=discrete,setup_type=self.stats['setup_type'],control_mode=self.stats['control_mode'],
            add_setup_tokens=self.native_config.add_setup_tokens,add_control_tokens=self.native_config.add_control_tokens,num_images=3)

    def batch(self,items,training):
        from PIL import Image
        records=[]
        for sample in items:
            images=[Image.fromarray(sample['decoded_images'][name].permute(1,2,0).contiguous().numpy())
                for name in ('cam_head','cam_left_wrist','cam_right_wrist')]
            records.append(dict(text=self.text(sample),images=images,
                actions=self.normalize(sample['actions']['joint'][:25].cuda(),'action'),
                state=sample['states']['joint'].cuda(),metadata=sample['metadata']))
        return records

    def inputs(self,records):
        kwargs=dict(text=[r['text'] for r in records],images=[r['images'] for r in records],return_tensors='pt',padding=True)
        # A singleton uses exactly the public predict_action processor path.
        if len(records)==1:kwargs.update(text=records[0]['text'],images=records[0]['images']);kwargs.pop('padding')
        values=self.processor(**kwargs)
        values=self.policy._move_inputs_to_device(values,torch.device('cuda:0'))
        return self.policy._drop_trivial_attention_mask(values)

    def dim_padding(self,count):
        return self.policy._build_action_dim_is_pad(action_dim=14,max_action_dim=self.native_action_width,batch_size=count,device=torch.device('cuda:0'))

    def predict(self,batch,seeds):
        self.policy.eval();self.clear_cache();native=[]
        pass
        graph_scope=self.eval_graph.installed() if self.eval_graph_enabled else contextlib.nullcontext()
        # Per-window original native calls guarantee the same random draw and
        # token/visual packing for every group size and either origin.
        with self.published_no_grad(),torch.autocast('cuda',dtype=torch.bfloat16),graph_scope:
            for record,seed in zip(batch,seeds):
                output=self.policy.model.generate_actions_from_inputs(**self.inputs([record]),
                    action_dim_is_pad=self.dim_padding(1),action_horizon=25,num_steps=10,
                    generator=torch.Generator(device='cuda').manual_seed(int(seed)))
                native.append(output)
        pass
        self.last_native_chunk=torch.cat(native).float()
        # Native _FeatureNormalizer returns a tensor in the normalized input
        # dtype before predict_action finally converts physical actions FP32.
        # Preserve that published BF16 physical rounding exactly.
        return self.decode(self.last_native_chunk).to(native[0].dtype).float()


    def close(self):
        if self.eval_graph is not None:self.eval_graph.close()

    def loss(self,records):
        inputs=self.inputs(records)
        with self.published_no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            encoded=self.policy.model(**inputs,use_cache=True)
            kv=self.policy.model._extract_kv_states(encoded.past_key_values)
            encoder_mask=self.policy.model._get_encoder_attention_mask(inputs['input_ids'],inputs.get('attention_mask'))
        expert=self.policy.model.action_expert
        expert.train();padding=self.dim_padding(len(records))
        valid=torch.ones((len(records),1,self.native_action_width),device='cuda',dtype=torch.bool) if padding is None else ~padding[:,None,:]
        actions=F.pad(torch.stack([r['actions'] for r in records]),(0,self.native_action_width-14))
        beta=torch.distributions.Beta(torch.tensor(1.,device='cuda'),torch.tensor(1.5,device='cuda'))
        timesteps=.001+.999*beta.sample((len(records),))
        noise=torch.randn_like(actions).masked_fill(~valid,0)
        xt=((1-timesteps[:,None,None])*noise+timesteps[:,None,None]*actions).masked_fill(~valid,0)
        target=actions-noise
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prediction=expert(xt,timesteps,encoder_kv_states=kv,encoder_attention_mask=encoder_mask)
        prediction=prediction.float().masked_fill(~valid,0)
        # Exact native padding reduction: sum valid dimensions / valid count,
        # then mean over all real windows and 25 non-padding time positions.
        return ((prediction-target).square()*valid).sum(-1).div(valid.sum(-1).clamp_min(1)).mean()


    def reset(self):
        with torch.no_grad():
            for name,p in self.trainable.items():p.copy_(self.snapshot[name],non_blocking=True);p.grad=None
        self.optimizer=self.config.get_optimizer_preset().build(self.trainable.values())
        self.scheduler=self.config.get_scheduler_preset().build(self.optimizer,512)
        torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.clear_cache();self.policy.eval()
