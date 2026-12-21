"""Complete GO-1 latent planner and published RoboDojo joint target adapter."""
from __future__ import annotations
import json,math,os,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from .common import DATA,ROOT,DELIVERY,pq
from .lora import LinearLowRank

OLD=DATA/'foundation'
SOURCE=ROOT/'sources/XPolicyLab/policy/GO1/AgiBot-World'
BASE=OLD/'assets/weights/m12'


class NativeProjectionMaster(torch.nn.Linear):
    """FP32 optimizer masters with the published linear operand dtype."""
    def __init__(self,original):
        torch.nn.Module.__init__(self)
        self.in_features=original.in_features;self.out_features=original.out_features
        self.native_dtype=original.weight.dtype
        self.weight=torch.nn.Parameter(original.weight.detach().float())
        self.bias=None if original.bias is None else torch.nn.Parameter(original.bias.detach().float())

    def forward(self,value):
        # Explicit casts preserve the original native GEMM path, including
        # four-dimensional KV projections where autocast of FP32 parameters
        # alone selected a numerically different linear implementation.
        weight=self.weight.to(self.native_dtype)
        bias=None if self.bias is None else self.bias.to(self.native_dtype)
        if not torch.is_grad_enabled():
            # ATen matmul's should_fold examines the weight requires_grad flag
            # even under no_grad. Preserve the native parameter flags after
            # casting; otherwise a non-contiguous 4D KV input takes a different
            # batched GEMM with different BF16 rounding at step zero.
            weight.requires_grad_(self.weight.requires_grad)
            if bias is not None:bias.requires_grad_(self.bias.requires_grad)
        return F.linear(value,weight,bias)


def native_imports():
    os.environ.update(USE_TF='0',USE_FLAX='0')
    sys.path[:0]=[str(OLD/'runtime/go1_deps'),str(OLD/'runtime/dm0_deps'),str(SOURCE)]
    from go1.internvl.model.go1 import GO1Model,GO1ModelConfig
    from go1.internvl.conversation import get_conv_template
    from transformers import AutoTokenizer
    return GO1Model,GO1ModelConfig,AutoTokenizer,get_conv_template


def load_policy(origin,eval_root,device='cpu'):
    Model,Config,Tokenizer,_=native_imports()
    config=Config.from_pretrained(eval_root,local_files_only=True)
    assert config.latent_planning and config.action_config.action_dim==config.action_config.state_dim==14
    assert config.action_chunk_size==30 and config.force_image_size==448
    config.llm_config.attn_implementation='eager';config.llm_config._attn_implementation='eager'
    config.vision_config.use_flash_attn=False;config.action_config.use_flash_attn=False
    path=BASE if origin=='base' else Path(eval_root)
    torch.manual_seed(2026)
    model,loading=Model.from_pretrained(path,config=config,local_files_only=True,torch_dtype=torch.bfloat16,
        ignore_mismatched_sizes=origin=='base',output_loading_info=True,_fast_init=True)
    allowed=('state_adaptor.','action_adaptor.','final_layer.')
    assert not loading['unexpected_keys'] and not loading.get('error_msgs'),loading
    if origin=='eval':assert not loading['missing_keys'] and not loading['mismatched_keys'],loading
    else:
        assert all(n.startswith(allowed) for n in loading['missing_keys']),loading
        assert all(n.startswith(allowed) for n,_,_ in loading['mismatched_keys']),loading
        mismatched={n for n,_,_ in loading['mismatched_keys']}
        permitted={'state_adaptor.0.weight','action_adaptor.0.weight',
            'final_layer.ffn_final.fc2.weight','final_layer.ffn_final.fc2.bias'}
        assert mismatched<=permitted,mismatched
        # Transformers fast loading leaves shape-mismatched tensors empty; initialize them directly.
        generator=torch.Generator(device='cpu').manual_seed(2026)
        with torch.no_grad():
            for name in sorted(mismatched):
                value=model.get_parameter(name)
                if name.startswith('final_layer.'):value.zero_()  # native init_linear_weights
                else:torch.nn.init.kaiming_uniform_(value,a=math.sqrt(5),generator=generator)
        loading['target_projector_initialization']=dict(seed=2026,tensors=sorted(mismatched),
            rule='native Kaiming-uniform input weights, native zero final output; unchanged matching checkpoint tensors retained',
            rng_scope='CPU generator shared in sorted missing-target-tensor order; independent of immutable backbone allocation')
    assert model.enable_lam and hasattr(model,'latent_planner')
    model.language_model.config.use_cache=True;model.language_model._set_output_logits(False)
    model.to(device)
    tokenizer=Tokenizer.from_pretrained(eval_root,local_files_only=True,trust_remote_code=True,use_fast=False,add_eos_token=False)
    tokenizer.model_max_length=2048;tokenizer.padding_side='right'
    assert tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')==model.img_context_token_id
    return model,config,tokenizer,path,loading


def install_adaptation(model):
    model.requires_grad_(False);installed=[];masters=[]
    # Retain every native action-expert layer and the complete latent planner.
    for name,child in list(model.action_model.named_modules()):
        if type(child) is not torch.nn.Linear:continue
        parent,_,leaf=name.rpartition('.')
        owner=model.action_model.get_submodule(parent) if parent else model.action_model
        setattr(owner,leaf,LinearLowRank(child,rank=8,alpha=16));installed.append(name)
    # Keep FP32 masters and cast to the original operand dtype on forward.
    for group in ('state_adaptor','action_adaptor','time_embedder','freq_embedder','final_layer','k_proj_layers','v_proj_layers'):
        root=getattr(model,group)
        for name,child in list(root.named_modules()):
            if type(child) is not torch.nn.Linear:continue
            parent,_,leaf=name.rpartition('.')
            owner=root.get_submodule(parent) if parent else root
            replacement=NativeProjectionMaster(child);setattr(owner,leaf,replacement)
            masters.extend(group+'.'+name+'.'+key for key,_ in replacement.named_parameters(recurse=False))
    assert installed and masters
    return dict(rank=8,alpha=16,action_expert_low_rank_modules=installed,native_projection_fp32_masters=masters,
        frozen_modules=['vision_model','language_model','mlp1','latent_planner','immutable full action-expert weights and native norms'],
        zero_output_initialization=True,projection_forward='explicit native BF16 weight/bias operands from differentiable FP32 optimizer masters',
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))


class GO1Branch:
    def __init__(self,origin,eval_root,microbatch=8,install=True):
        assert microbatch in (1,2,4,8)
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.policy,self.config,self.tokenizer,self.init_path,self.loading=load_policy(origin,eval_root,'cuda:0')
        self.origin=origin;self.microbatch=microbatch;self.horizon=30;self.action_width=14;self.action_mode='joint'
        self.action_contract_id='arx_x5_joint14_25Hz_physical'
        self.adaptation=None
        self.raw_stats=json.loads((DELIVERY/'m12.json').read_text())
        self.stats={name:{key:torch.tensor(v,device='cuda:0',dtype=torch.float64) for key,v in self.raw_stats[name].items() if key in ('mean','std')} for name in ('state','action')}
        self.token_cache={}
        self.initialization=dict(source=str(SOURCE),checkpoint_loading=self.loading,target_statistics={name:self.raw_stats[name] for name in ('state','action')},
            normalization='published target state/action z-score+1e-6; physical decode action*std+mean exactly as native GO1Infer',
            action_encoding='absolute physical joint14; grippers6/13 included, source25Hz',
            image_order=['cam_head','cam_right_wrist','cam_left_wrist'],image_resolution=448,
            image_preprocessing='native PIL bicubic448 and ImageNet normalization; native JPEG quality75..100 on training views',
            prompt='What action should the robot take to {instruction}?; native internvl2_5 template, three256-token images',
            native_horizon=30,latent_planner='complete published native latent planner retained and used in every forward',
            objective='unmodified native GO1 sample-prediction diffusion action loss, DDPM1000 training and DPMsolver5 evaluation',
            optimizer='AdamW lr2e-5,betas0.9/0.999,epsilon1e-8,weight_decay0.01; native1000-step warmup,512 total updates',
            microbatch=microbatch,effective_batch_windows=8,precision='native BF16 frozen weights, activations and explicit projection forward operands; FP32 projection masters and zero-output low-rank optimizer parameters')
        if install:self.install()

    def install(self):
        assert self.adaptation is None
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.adaptation=install_adaptation(self.policy);self.initialization['adaptation']=self.adaptation
        self.trainable={n:p for n,p in self.policy.named_parameters() if p.requires_grad}
        self.snapshot={n:p.detach().to('cpu',copy=True).pin_memory() for n,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        self.reset()

    def reset(self):
        self.optimizer=None
        with torch.no_grad():
            for name,param in self.trainable.items():param.copy_(self.snapshot[name],non_blocking=True);param.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=torch.optim.AdamW(list(self.trainable.values()),lr=2e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01)
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,lambda step:min(1.,step/1000))
        assert not self.optimizer.state

    def tokens(self,instruction):
        if instruction in self.token_cache:return self.token_cache[instruction]
        _,_,_,get_template=native_imports();template=get_template('internvl2_5')
        image=('<img>'+'<IMG_CONTEXT>'*self.policy.num_image_token+'</img>')*3
        pieces=[f'<|im_start|>system\n{template.system_message}<|im_end|>\n',
            f'<|im_start|>user\n{image}What action should the robot take to {instruction}?<|im_end|>\n',
            '<|im_start|>assistant\n<|im_end|>\n']
        if self.tokenizer.add_bos_token:pieces[0]=self.tokenizer.bos_token+pieces[0]
        values=[]
        for piece in pieces:
            ids=self.tokenizer(piece,add_special_tokens=True).input_ids
            values.extend(ids[1:] if self.tokenizer.add_bos_token else ids)
        assert len(values)<=2048
        assert values.count(self.policy.img_context_token_id)==3*self.policy.num_image_token
        self.token_cache[instruction]=values
        return values

    def batch(self,samples,training):
        from PIL import Image
        from torchvision.io import encode_jpeg,decode_jpeg
        from torchvision.transforms import functional as TF,InterpolationMode
        out=[]
        for item in samples:
            pixels=[]
            for camera in ('cam_head','cam_right_wrist','cam_left_wrist'):
                raw=item['decoded_images'][camera]
                if training:
                    quality=int(torch.randint(75,101,(),device='cuda:0'))
                    raw=decode_jpeg(encode_jpeg(raw,quality=quality))
                # Exact native torchvision PIL interpolation; decoder and PIL
                # I/O stay on CPU, all tensor normalization is on CUDA.
                image=Image.fromarray(raw.permute(1,2,0).contiguous().numpy())
                image=TF.resize(image,[448,448],InterpolationMode.BICUBIC)
                value=TF.pil_to_tensor(image).to('cuda:0',dtype=torch.float32).div_(255)
                pixels.append((value-value.new_tensor([.485,.456,.406])[:,None,None])/value.new_tensor([.229,.224,.225])[:,None,None])
            ids=torch.tensor(self.tokens(item['metadata']['instruction']),device='cuda:0',dtype=torch.long)[None]
            state=item['states']['joint'].to('cuda:0').double();stats=self.stats['state']
            data=dict(input_ids=ids,attention_mask=ids!=self.tokenizer.pad_token_id,
                position_ids=torch.arange(ids.shape[1],device='cuda:0')[None],pixel_values=torch.stack(pixels).to(torch.bfloat16),
                image_flags=torch.ones((3,1),device='cuda:0',dtype=torch.long),state=((state-stats['mean'])/(stats['std']+1e-6)).to(torch.bfloat16)[None,None],
                ctrl_freqs=torch.tensor([[25.]],device='cuda:0',dtype=torch.bfloat16))
            if training:
                stats=self.stats['action'];action=item['actions']['joint'][:30].to('cuda:0').double()
                data['action_gts']=((action-stats['mean'])/(stats['std']+1e-6)).to(torch.bfloat16)[None]
            out.append(data)
        return out

    def collate(self,batch):
        width=max(b['input_ids'].shape[1] for b in batch);out={}
        for key in batch[0]:
            if key in ('input_ids','attention_mask','position_ids'):
                pad=self.tokenizer.pad_token_id if key=='input_ids' else 1 if key=='position_ids' else 0
                out[key]=torch.cat([F.pad(b[key],(0,width-b[key].shape[1]),value=pad) for b in batch],0)
            else:out[key]=torch.cat([b[key] for b in batch],0)
        return out

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.policy.eval()
        if seeds is None:seeds=[seed+i for i in range(len(batch))]
        values=[]
        for current,seed in zip(batch,seeds):
            torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
            with torch.autocast('cuda',dtype=torch.bfloat16):out=self.policy(**current,return_dict=True)
            values.append(out.action_logits.float())
        native=torch.cat(values,0);stats=self.stats['action'];self.last_native_chunk=native
        self.native_action_contract_id='go1_joint14_absolute_zscore_25Hz';self.native_dimension_mask=[True]*14
        return (native.double()*stats['std']+stats['mean']).float()
