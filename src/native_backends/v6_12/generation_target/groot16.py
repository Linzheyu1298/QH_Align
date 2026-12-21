from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""Pinned native GR00T N1.6 construction without a second Eagle checkpoint."""
import json
import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from . import CACHE

CODE=CACHE/'code/GR00T16_native-ead52833afbbf4243f8cd5e7664f48a94de03b19'
BASE=CACHE/'models/groot16'
RECIPE=CACHE/'models/groot16_rc_recipe/checkpoint-120000'
EAGLE=CODE/'gr00t/model/modules/nvidia/Eagle-Block2A-2B-v2'

def native_imports():
    os.environ['HF_MODULES_CACHE']=str(CACHE/'runtime/groot16_hf_modules')
    os.environ['NO_ALBUMENTATIONS_UPDATE']='1'
    prior=Path(str(_assets/'shared/assets/runtime/groot17_deps'))
    sys.path[:0]=[str(CACHE/'runtime/groot16_deps'),str(prior),str(CODE)]
    import transformers.image_utils as image_utils
    if not hasattr(image_utils,'VideoInput'):
        from transformers.video_utils import VideoInput
        image_utils.VideoInput=VideoInput
    for name,rel in [('gr00t','gr00t'),('gr00t.model','gr00t/model')]:
        if name not in sys.modules:
            mod=types.ModuleType(name);mod.__path__=[str(CODE/rel)];sys.modules[name]=mod
    from gr00t.model.gr00t_n1d6 import gr00t_n1d6 as native
    from gr00t.model.modules.eagle_backbone import EagleBackbone
    import torch
    from transformers import AutoConfig,AutoModel,Qwen3ForCausalLM
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    class LocalEagle(EagleBackbone):
        def __init__(self,model_name,tune_llm=False,tune_visual=False,select_layer=-1,
                reproject_vision=True,use_flash_attention=False,projector_dim=-1,load_bf16=False,
                tune_top_llm_layers=0,trainable_params_fp32=False,transformers_loading_kwargs=None):
            torch.nn.Module.__init__(self)
            if model_name!='nvidia/Eagle-Block2A-2B-v2':raise ValueError('N1.6 native Eagle identity')
            cfg=AutoConfig.from_pretrained(EAGLE,trust_remote_code=True,local_files_only=True)
            cfg._attn_implementation='sdpa';cfg.text_config._attn_implementation='sdpa';cfg.vision_config._attn_implementation='sdpa'
            cls=get_class_from_dynamic_module(cfg.auto_map['AutoModel'],str(EAGLE),local_files_only=True)
            module=sys.modules[cls.__module__]
            vision=module.Siglip2VisionModel(cfg.vision_config)
            language=Qwen3ForCausalLM(cfg.text_config)
            # Construct Eagle from local components to avoid its forced FlashAttention2 setting.
            self.model=cls(cfg,vision_model=vision,language_model=language)
            if load_bf16:self.model.to(dtype=torch.bfloat16)
            while len(self.model.language_model.model.layers)>select_layer:self.model.language_model.model.layers.pop(-1)
            self.select_layer=select_layer
            self.set_trainable_parameters(tune_llm,tune_visual,tune_top_llm_layers)
            if load_bf16 and trainable_params_fp32:
                for p in self.parameters():
                    if p.requires_grad:p.data=p.data.float()
    native.EagleBackbone=LocalEagle
    return native

def load(device='cuda'):
    import torch
    native=native_imports()
    from gr00t.configs.model.gr00t_n1d6 import Gr00tN1d6Config
    from transformers.modeling_utils import no_init_weights
    cfg=Gr00tN1d6Config.from_pretrained(BASE,local_files_only=True)
    # Skip HF random init; all weights are loaded below and Siglip2Model is unused.
    with torch.device(device),no_init_weights():model=native.Gr00tN1d6(cfg)
    expected=set(model.state_dict());loaded=set();files=[]
    from safetensors.torch import load_file
    for path in sorted(BASE.glob('model-*.safetensors')):
        values=load_file(str(path),device=device)
        if loaded&set(values) or set(values)-expected:raise RuntimeError('N1.6 complete source key identity')
        out=model.load_state_dict(values,strict=False)
        if out.unexpected_keys:raise RuntimeError('N1.6 unexpected native source tensors')
        loaded.update(values);files.append(dict(path=str(path),bytes=path.stat().st_size));del values
    if loaded!=expected:raise RuntimeError(('N1.6 missing native tensors',sorted(expected-loaded)[:20]))
    # The source action head's training parameters use FP32 masters with native
    # BF16 autocast, as already specified for the trainable top Eagle layers.
    for p in model.parameters():
        p.data=p.data.float() if p.requires_grad else p.data.bfloat16()
    return model.eval(),dict(model_id=25,source_checkpoint=str(BASE),source_revision='ead52833afbbf4243f8cd5e7664f48a94de03b19',
        base_revision='d0814e7ecb19202e7c8468b46098b0b7ef3a6d61',base_files=files,loaded_tensors=len(loaded),all_native_keys_restored=True,
        native_horizon=cfg.action_horizon,NFE=cfg.num_inference_timesteps,native_action_dim=cfg.max_action_dim,
        total_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        actual_attention_backend='native Eagle/SigLIP2/Qwen3 SDPA via native constructor component injection',
        architecture_replacement=False,additional_Eagle_weight_download=False,CPU_optimizer_offload=False,
        training_scope='native action head plus original top4 Eagle language layers; frozen vision and remaining language',
        precision='frozen BF16, native trainable FP32 masters with BF16 autocast')

class Reader:
    def __init__(self,adapter):self.adapter=adapter;self.handles=[];self.records={};self.prefix_calls=0
    @contextmanager
    def capture(self,batch,instructions):
        import torch
        from ..supplement.readout import pool
        self.prefix_calls=0;self.records={}
        inputs=batch['native_inputs'];mask=inputs['attention_mask'].bool();ids=inputs['input_ids']
        def observe(module,args,value):
            Z=value['backbone_features'];image=ids==self.adapter.policy.backbone.model.config.image_token_index
            for name,selected in [('native_prefix',mask),('image_task_span',mask&(image|batch['task_mask']))]:
                self.records['P3-VT',name]=pool(Z,selected)
            self.prefix_calls+=1
        h=self.adapter.policy.backbone.register_forward_hook(observe)
        try:yield self
        finally:h.remove()

class Branch:
    alignment_readout='P3-VT'
    readout_family='native_Eagle_VLM_selected_layer16'
    def __init__(self,benchmark):
        import torch
        if benchmark!='robocasa365':raise ValueError('N1.6 current native profile is full RC mobile state16/action12')
        self.policy,self.initialization=load('cuda:0');self.init_path=BASE;self.model_id=25
        self.horizon=50;self.action_width=12;self.action_mode='mobile12';self.action_contract_id='official_RC_mobile12_full_command_canonical_order'
        self.processor=self.policy.collator.processor;self.reader=Reader(self)
        self.publication={k:json.loads((RECIPE/(k+'.json')).read_text()) for k in ('processor_config','statistics','embodiment_id')}
        options=self.publication['processor_config']['processor_kwargs'];self.options=options;profile=options['modality_configs']['new_embodiment']
        if profile['action']['delta_indices']!=list(range(16)) or any(c['rep']!='ABSOLUTE' for c in profile['action']['action_configs']):raise RuntimeError('N1.6 exact published RC action slots/type')
        self.embodiment=self.publication['embodiment_id']['new_embodiment'];self.stats={}
        stats=self.publication['statistics']['new_embodiment']
        for kind in ('state','action'):
            self.stats[kind]={field:torch.cat([torch.tensor(stats[kind][key][field],device='cuda',dtype=torch.float64) for key in profile[kind]['modality_keys']]) for field in ('min','max')}
        self.trainable=[p for p in self.policy.parameters() if p.requires_grad]
        self.snapshot={k:v.detach().cpu().clone().pin_memory() for k,v in self.policy.state_dict().items()}
        self.original_rng=dict(cpu=torch.get_rng_state().clone(),cuda=torch.cuda.get_rng_state().clone())
        self.initialization.update(target_profile=str(RECIPE),target_profile_revision='a18827d53a713bff27a78925f021bc57e0f55512',embodiment_id=self.embodiment,
            native_issued_action_horizon=16,native_head_horizon=50,full_mobile_action_channels=12,
            normalization='original fixed native min/max, isclose-degenerate channels zero; clip encoded state/action and decoded actions; all target actions ABSOLUTE',
            image_processing='CUDA port of native square padding/256 shortest edge/fractional crop0.95/256 resize; native Eagle fast CUDA rescale-normalize; original camera order wrist/left/right',
            language='original formalized lowercase punctuation-stripped instruction; original native Eagle chat template/tokenizer',
            optimizer='native AdamW nominal1e-4 beta.9/.999 eps1e-8 decay1e-5 clip1; effective batch8, microbatch1, constant nominal schedule')
        self.reset()
    def reset(self):
        import torch
        self.optimizer=None
        with torch.no_grad():
            for k,v in self.policy.state_dict().items():v.copy_(self.snapshot[k],non_blocking=True)
            for p in self.trainable:p.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=torch.optim.AdamW(self.trainable,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=1e-5,fused=True)
        self.nominal_lrs=[1e-4];self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,lambda _:1.)
    def normalize(self,value,kind):
        import torch
        s=self.stats[kind];x=value.double();active=~torch.isclose(s['max'],s['min'],rtol=1e-5,atol=1e-8)
        return torch.where(active,2*(x-s['min'])/torch.where(active,s['max']-s['min'],1.)-1,0.).clamp(-1,1).float()
    def encode(self,command):
        import torch.nn.functional as F
        from .rc365 import ACTION_PERM
        return F.pad(self.normalize(command[...,ACTION_PERM],'action'),(0,116))
    def decode(self,native):
        import torch
        from .rc365 import ACTION_PERM
        s=self.stats['action'];raw=(native[...,:12].double().clamp(-1,1)+1)/2*(s['max']-s['min'])+s['min']
        return raw.index_select(-1,torch.argsort(torch.tensor(ACTION_PERM,device=raw.device))).float()
    def images(self,item,training):
        import torch
        import torch.nn.functional as F
        from torchvision.transforms import functional as VF
        images=[];crop_fraction=self.options['crop_fraction']
        if training:
            crop_xy=torch.rand(2,device='cuda');amount=self.options['color_jitter_params']
            strengths=torch.tensor([amount[k] for k in ('brightness','contrast','saturation','hue')],device='cuda')
            factors=(torch.rand(4,device='cuda')*2-1)*strengths;factors[:3]+=1;order=torch.randperm(4,device='cuda').tolist()
        for camera in ('left_wrist_0_rgb','base_0_rgb','right_wrist_0_rgb'):
            x=item['decoded_images'][camera].cuda();h,w=x.shape[-2:];side=max(h,w)
            x=F.pad(x,((side-w)//2,side-w-(side-w)//2,(side-h)//2,side-h-(side-h)//2))
            x=F.interpolate(x[None].float(),(256,256),mode='area')[0].round().clamp(0,255).byte()
            c=int(256*crop_fraction);top=int(crop_xy[0]*(257-c)) if training else (256-c)//2;left=int(crop_xy[1]*(257-c)) if training else (256-c)//2
            x=F.interpolate(x[None,:,top:top+c,left:left+c].float(),(256,256),mode='area')[0].round().clamp(0,255).byte()
            if training:
                ops=(VF.adjust_brightness,VF.adjust_contrast,VF.adjust_saturation,VF.adjust_hue)
                for i in order:x=ops[i](x,float(factors[i]))
            # The native collator additionally calls Eagle fetch_image after
            # the robot augmentation. Its smart_resize rounds both dimensions
            # to multiples of28 (256 ->252), before the fast normalization.
            source=sys.modules[type(self.processor).__module__]
            rh,rw=source.smart_resize(x.shape[-2],x.shape[-1],factor=source.IMAGE_FACTOR,min_pixels=source.MIN_PIXELS,max_pixels=source.MAX_PIXELS)
            x=F.interpolate(x[None].float(),(rh,rw),mode='bicubic',align_corners=False,antialias=True)[0].round().clamp(0,255).byte()
            images.append(x)
        return images
    def single(self,item,training):
        import re
        import torch
        import torch.nn.functional as F
        language=re.sub(r'[^\w\s]','',item['metadata']['instruction'].lower())
        images=self.images(item,training)
        conversation=[dict(role='user',content=[dict(type='text',text=language)]+[dict(type='image',image=x) for x in images])]
        text=self.processor.apply_chat_template(conversation,tokenize=False,add_generation_prompt=False)
        inputs=dict(self.processor(text=text,images=images,return_tensors='pt',images_kwargs=dict(device='cuda',do_resize=False)))
        # The original SigLIP2 embedding consumes a list of BCHW image groups;
        # preserve that native grouping instead of flattening its batch axis.
        inputs={k:([x.cuda() for x in v] if isinstance(v,list) else v.cuda()) for k,v in inputs.items() if k in ('input_ids','attention_mask','pixel_values')}
        # Preserve the exact same rendered token stream while identifying only
        # source task tokens, excluding image headers and conversation tokens.
        ids=inputs['input_ids'];rendered=self.processor.tokenizer.decode(ids[0],skip_special_tokens=False)
        offsets=self.processor.tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
        if offsets['input_ids']!=ids[0].tolist():raise RuntimeError('N1.6 exact rendered token/offset identity')
        start=rendered.find(language)
        if start<0:raise RuntimeError('N1.6 exact native task span')
        task_mask=torch.tensor([[b>start and a<start+len(language) and b>a for a,b in offsets['offset_mapping']]],device='cuda')
        state=item['states']['mobile12'];perm=tuple(range(7,16))+tuple(range(7))
        inputs.update(state=F.pad(self.normalize(state[list(perm)],'state'),(0,112))[None,None],embodiment_id=torch.tensor([self.embodiment],device='cuda'))
        if training:
            action=F.pad(self.encode(item['actions']['mobile12'][:16]),(0,0,0,34));mask=torch.zeros((50,128),device='cuda');mask[:16,:12]=1
            inputs.update(action=action[None],action_mask=mask[None])
        return dict(native_inputs=inputs,task_mask=task_mask)
    def batch(self,items,training):
        rows=[self.single(item,training) for item in items]
        return dict(microbatches=rows) if training else rows[0]
    def predict(self,batch,seeds=None,seed=None):
        import torch
        self.policy.eval();seed=int((seeds or [seed])[0]);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):out=self.policy.get_action(dict(batch['native_inputs']))
        return self.decode(out['action_pred'][:,:16])

from .native_capture import GrootGenerationCapture
class Capture(GrootGenerationCapture):
    def __init__(self,adapter,mid):
        self.adapter=adapter;self.mid=mid;self.core=adapter.policy;self.horizon=50;self.effective_width=12
        self.head=adapter.policy.action_head.model.proj_out_2;self.prediction_type='forward_time_flow_derivative'
    def select(self,value):return value[:,-50:]
    def native_to_physical(self,U,item):return self.adapter.decode(U)
    def expert_native(self,item):return self.adapter.encode(item['actions']['mobile12'][:16])
    def generation_contract(self):
        row=super().generation_contract();row.update(model_id=25,benchmark='robocasa365',effective_channels=list(range(12)),padding_channels=list(range(12,128)),
            native_horizon=50,native_execution_horizon=16,H_width=1536,native_action_channels=128,
            normalization='published RC fixed min/max; all12 action channels ABSOLUTE; native decoded action clipping',
            physical_action_contract='original full canonical mobile command12 including base and mode',
            code_revision='native_N1.6_ead5283_with_CUDA_RC_processor.1',readout_family=self.adapter.readout_family)
        return row
