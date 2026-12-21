"""Pinned RoboDojo InternVLA-A1 action and foresight adapter, paired origins."""
from __future__ import annotations
import importlib.util,json,os,sys,types
from pathlib import Path
import torch
import torch.nn.functional as F
from .common import DATA,ROOT

OLD=DATA/'foundation'
SOURCE=ROOT/'sources/XPolicyLab/policy/InternVLA_A1/internvla_a1'
BASE=OLD/'assets/weights/m08'
PROCESSOR=OLD/'assets/components/qwen3vl_2b_processor'


def native_imports():
    os.environ['COSMOS_PATH']=str(BASE)
    os.environ['QWEN3_2B_PATH']=str(PROCESSOR)
    sys.path[:0]=[str(OLD/'runtime/intern_a1_deps'),str(SOURCE/'src')]
    name='transformers.models.qwen3_vl.modeling_qwen3_vl'
    import transformers.models.qwen3_vl as package
    original=SOURCE/'src/lerobot/policies/InternVLA_A1_3B/transformers_replace/models/qwen3_vl/modeling_qwen3_vl.py'
    spec=importlib.util.spec_from_file_location(name,original)
    patched=importlib.util.module_from_spec(spec);sys.modules[name]=patched;spec.loader.exec_module(patched)
    for key,value in vars(patched).items():
        if key.startswith('Qwen3VL'):setattr(package,key,value)
    package.modeling_qwen3_vl=patched
    if 'lerobot.policies' not in sys.modules:
        policies=types.ModuleType('lerobot.policies');policies.__path__=[str(SOURCE/'src/lerobot/policies')]
        sys.modules['lerobot.policies']=policies
    from lerobot.policies.InternVLA_A1_3B import modeling_internvla_a1 as native
    from lerobot.policies.InternVLA_A1_3B.configuration_internvla_a1 import QwenA1Config
    return native,QwenA1Config


def load_policy(origin,eval_root,device='cuda:0'):
    native,Config=native_imports()
    from transformers import Qwen3VLProcessor
    from transformers.modeling_utils import no_init_weights
    from safetensors.torch import load_model
    import draccus,huggingface_hub
    exported=json.loads((Path(eval_root)/'config.json').read_text());exported.pop('type',None)
    config=draccus.decode(Config,exported)
    assert config.chunk_size==50 and config.max_action_dim==32 and config.max_state_dim==32
    config.device='cpu';config.freeze_vision_encoder=True;config.train_expert_only=True
    config.gradient_checkpointing=True;config.compile_model=False
    qwen_class=native.Qwen3VLForConditionalGeneration
    old_from_pretrained=qwen_class.from_pretrained;old_tokenizer=native.ImageTokenizer
    old_snapshot=huggingface_hub.snapshot_download
    def qwen_config_only(_path,*,config,**_):return qwen_class(config)
    class EmbeddedCosmos(old_tokenizer):
        def __init__(self,**_):
            torch.nn.Module.__init__(self)
            from lerobot.policies.InternVLA_A1_3B.cosmos_tokenizer.networks.configs import continuous_image
            from lerobot.policies.InternVLA_A1_3B.cosmos_tokenizer.networks.continuous_image import ContinuousImageTokenizer
            module=ContinuousImageTokenizer(**{**continuous_image,'spatial_compression':8})
            self._full_model=None;self._enc_model=module.encoder_jit().to(torch.bfloat16)
            self._dec_model=module.decoder_jit().to(torch.bfloat16);self._device='cpu';self._dtype=torch.bfloat16
    def embedded_snapshot(*args,**kwargs):
        assert kwargs.get('repo_id')=='nvidia/Cosmos-Tokenizer-CI8x8'
        return str(BASE)
    path=BASE if origin=='base' else Path(eval_root)
    try:
        qwen_class.from_pretrained=staticmethod(qwen_config_only);native.ImageTokenizer=EmbeddedCosmos
        huggingface_hub.snapshot_download=embedded_snapshot
        with no_init_weights():policy=native.QwenA1Policy(config)
        for module in [policy.model.cosmos._enc_model.encoder.patcher,
                       policy.model.cosmos._dec_model.decoder.unpatcher]:
            for key in ['_arange','wavelets']:module._non_persistent_buffers_set.discard(key)
        policy.model.qwen3_vl_with_expert.und_expert.tie_weights()
        missing,unexpected=load_model(policy,str(path/'model.safetensors'),strict=True,device='cpu')
        assert not missing and not unexpected
    finally:
        qwen_class.from_pretrained=old_from_pretrained;native.ImageTokenizer=old_tokenizer
        huggingface_hub.snapshot_download=old_snapshot
    config.device=device;policy.to(device);policy.model.set_requires_grad()
    processor=Qwen3VLProcessor.from_pretrained(PROCESSOR,local_files_only=True)
    processor.tokenizer.padding_side='right'
    return policy,config,processor,path


class InternA1Branch:
    def __init__(self,origin,eval_root,microbatch=1):
        assert microbatch in (1,2,4,8)
        torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
        self.policy,self.config,self.processor,self.init_path=load_policy(origin,eval_root)
        self.origin=origin;self.microbatch=microbatch;self.horizon=50;self.action_width=14;self.action_mode='joint'
        self.action_contract_id='arx_x5_joint14_25Hz_physical'
        self.trainable={n:p for n,p in self.policy.named_parameters() if p.requires_grad}
        assert self.trainable and not any('.und_expert.' in n or '.cosmos.' in n for n in self.trainable)
        self.snapshot={n:p.detach().to('cpu',copy=True).pin_memory() for n,p in self.trainable.items()}
        self.original_rng={'cpu':torch.get_rng_state().clone(),'cuda':torch.cuda.get_rng_state().clone()}
        raw=json.loads((Path(eval_root)/'stats.json').read_text())
        assert set(raw)=={'unified_robot'}
        self.raw_stats={k:raw['unified_robot'][k] for k in ('observation.state','action')}
        self.stats={k:{n:torch.tensor(values,dtype=torch.float32,device='cuda:0') for n,values in r.items() if n in ('min','max','mean','std')} for k,r in self.raw_stats.items()}
        assert all(len(r['mean'])==14 for r in self.stats.values())
        self.delta_mask=torch.ones(14,dtype=torch.float32,device='cuda:0');self.delta_mask[[6,13]]=0
        self.initialization={'source':str(SOURCE),'target_stats':self.raw_stats,'stats_key':'unified_robot',
            'normalization':'published mean/std+1e-6 both origins, physical14 then native32 padding',
            'image_context':'three real cameras, native bilinear aspect-preserving padding224, history15/current/foresight15 at25Hz; future only train-side native Cosmos target',
            'action_encoding':'joint12 delta to observed state; grippers6,13 absolute, inverse physical14',
            'recipe':'native train_expert_only and freeze_vision_encoder, action flow loss + lambda_gen0.01 native Cosmos foresight loss, native optimizer/scheduler, gradient checkpointing; cumulative8 windows in fixed admitted microbatch groups',
            'precision':'native autocast BF16, preserved native parameter dtypes; saved physical predictions FP32',
            'microbatch':microbatch,'native_chunk':50,'all_native_padded_output_channels_preserved':True}
        self.reset()

    def reset(self):
        self.optimizer=None
        with torch.no_grad():
            for n,p in self.trainable.items():p.copy_(self.snapshot[n],non_blocking=True);p.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        self.optimizer=self.config.get_optimizer_preset().build(list(self.trainable.values()))
        self.scheduler=self.config.get_scheduler_preset().build(self.optimizer,512)
        assert not self.optimizer.state

    def _one(self,item,training):
        from lerobot.transforms.utils import resize_with_pad
        images=[]
        for camera in ('cam_head','cam_left_wrist','cam_right_wrist'):
            current=item['decoded_images'][camera]
            past=item['decoded_context_images'][camera][-15]
            future=item['decoded_context_images'][camera][15] if training else torch.zeros_like(current)
            image=torch.stack((past,current,future)).to('cuda:0',dtype=torch.float32).div_(255)
            images.append(resize_with_pad(image,224,224))
        ids=[];mask=[];pixels=[];grids=[]
        for image in images:
            encoded=self.processor.image_processor(image[1],do_rescale=False,return_tensors='pt')
            grid=encoded.image_grid_thw.to('cuda:0',dtype=torch.long)
            pixels.append(encoded.pixel_values.to('cuda:0'));grids.append(grid)
            count=int(grid.prod(-1).sum())//4
            ids.extend([self.processor.vision_start_token_id]+[self.processor.image_token_id]*count+[self.processor.vision_end_token_id]);mask.extend([True]*(count+2))
        language=self.processor.tokenizer(item['metadata']['instruction'],max_length=48,padding='max_length',truncation=True)
        ids.extend(language.input_ids);mask.extend(language.attention_mask)
        result={'observation.pixel_values':torch.cat(pixels,0)[None],
            'observation.image_grid_thw':torch.cat(grids,0)[None],
            'observation.input_ids':torch.tensor([ids],device='cuda:0',dtype=torch.long),
            'observation.attention_mask':torch.tensor([mask],device='cuda:0',dtype=torch.bool)}
        for i,image in enumerate(images):
            result[f'observation.images.image{i}']=image[None]
            result[f'observation.images.image{i}_mask']=torch.tensor([True],device='cuda:0')
        state=item['states']['joint'].to('cuda:0');stats=self.stats['observation.state']
        result['observation.state']=F.pad((state-stats['mean'])/(stats['std']+1e-6),(0,18))[None]
        if training:
            physical=item['actions']['joint'][:50].to('cuda:0')
            action=physical-state[None]*self.delta_mask;stats=self.stats['action']
            result['action']=F.pad((action-stats['mean'])/(stats['std']+1e-6),(0,18))[None]
        return result,state

    def batch(self,samples,training):return [self._one(item,training) for item in samples]

    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.policy.eval()
        if seeds is None:seeds=[seed+i for i in range(len(batch))]
        output=[];stats=self.stats['action']
        for (item,state),seed in zip(batch,seeds):
            torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
            with torch.autocast('cuda',dtype=torch.bfloat16):native,_=self.policy.predict_action_chunk(item,decode_image=False)
            output.append(native[:,:,:14].float()*(stats['std']+1e-6)+stats['mean']+state[None,None]*self.delta_mask)
        return torch.cat(output,0).float()
