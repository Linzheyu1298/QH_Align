"""Native Evo-1 base: original InternVL3 builder and exactly retained new head."""
from contextlib import contextmanager
import ast
import inspect
import json
import logging
import os
import sys
import textwrap
from enum import Enum
import torch
import torch.nn.functional as F
from . import CACHE
from .control import reservation
from ..supplement.readout import pool

CODE=CACHE/'code/Evo-1-5fd14b015013c4fd0aacf5f8f48f868ca9b870a2/Evo_1'
RECIPE=CACHE/'models/evo_recipe'

def native_classes():
    sys.path.insert(0,str(CACHE/'runtime/rdt_deps'))
    sys.path.insert(0,str(CODE))
    from config import EvoConfig
    from scripts.Evo1 import EVO1
    class NormalizationType(str,Enum):
        NORMAL='normal'
        BOUNDS='bounds'
        BOUNDS_Q99='bounds_q99'
    # Load only the normalizer and normalization method without extra server/dataset imports.
    path=CODE/'scripts/Evo1_server.py';tree=ast.parse(path.read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Normalizer')
    scope=dict(torch=torch,json=json,logging=logging,NormalizationType=NormalizationType)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),str(path),'exec'),scope)
    data=CODE/'dataset/lerobot_dataset_pretrain_mp.py'
    method=next(n for n in ast.walk(ast.parse(data.read_text())) if isinstance(n,ast.FunctionDef) and n.name=='_normalize_tensor')
    training={**scope};exec(compile(ast.fix_missing_locations(ast.Module(body=[method],type_ignores=[])),str(data),'exec'),training)
    return EvoConfig,EVO1,scope['Normalizer'],training['_normalize_tensor']

class Reader:
    def __init__(self,adapter):self.adapter=adapter;self.handles=[];self.records={};self.prefix_calls=0
    @contextmanager
    def capture(self,batch,instructions):
        self.records={};self.prefix_calls=0;embed=self.adapter.policy.embedder
        original=embed._prepare_and_fuse_embeddings;native_inputs={}
        def inputs(prompts,vit,masks,tiles):
            result=original(prompts,vit,masks,tiles)
            ids=embed.tokenizer(prompts,return_tensors='pt',padding='max_length',truncation=True,max_length=1024)['input_ids'].cuda()
            native_inputs.update(ids=ids,attention=result[1].bool())
            return result
        embed._prepare_and_fuse_embeddings=inputs
        def observed(module,args,kwargs,result):
            hidden=result.logits if hasattr(result,'logits') else result[0]
            ids=native_inputs['ids'];attention=native_inputs['attention'];strict=ids==embed.img_context_token_id
            for bi,text in enumerate(instructions):
                tokens=embed.tokenizer(text.strip(),add_special_tokens=False)['input_ids'];values=ids[bi].tolist()
                starts=[i for i in range(len(values)-len(tokens)+1) if values[i:i+len(tokens)]==tokens]
                if len(starts)!=1:raise RuntimeError('Evo native task-token subsequence identity')
                strict[bi,starts[0]:starts[0]+len(tokens)]=True
            for name,mask in [('native_prefix',attention),('image_task_span',strict&attention)]:
                self.records['P3-VT',name]=pool(hidden,mask)
            self.prefix_calls+=1
        handle=embed.model.language_model.register_forward_hook(observed,with_kwargs=True)
        try:yield self
        finally:handle.remove();embed._prepare_and_fuse_embeddings=original

class Branch:
    nominal_lrs=[1e-5,1e-5]
    def __init__(self,benchmark):
        if benchmark!='robotwin':raise ValueError('Evo release per-task native normalizer is RoboTwin-specific')
        Config,Model,Normalizer,training_normalize=native_classes()
        cfg=json.loads((RECIPE/'config.json').read_text())
        cfg.update(vlm_name=str(CACHE/'models/evo_vlm'),device='cuda',lr=1e-5,weight_decay=.001,
            resume=False,finetune_vlm=True,finetune_action_head=True)
        self.config=Config.from_dict(cfg)
        with torch.device('cuda'):self.policy=Model(self.config)
        self.policy.set_finetune_flags()
        self.init_path=CACHE/'models/evo_native_head_init.pt'
        head=self.policy.action_head
        if self.init_path.exists():head.load_state_dict(torch.load(self.init_path,map_location='cuda',weights_only=False),strict=True)
        else:
            size=sum(v.numel()*v.element_size() for v in head.state_dict().values())+1_000_000
            with reservation('evo_native_head_init',size,paths=[str(self.init_path)]):
                tmp=self.init_path.with_suffix('.part');torch.save(head.state_dict(),tmp);os.replace(tmp,self.init_path)
        self.policy.float()
        # Native InternVL uses BF16 embeddings and scatter-assignment from its
        # BF16 visual projector. Keep that operand dtype with FP32 masters.
        self._embedding_dtype_handle=self.policy.embedder.model.language_model.get_input_embeddings().register_forward_hook(
            lambda module,args,value:value.to(torch.bfloat16))
        self.normalizer=Normalizer(str(RECIPE/'norm_stats.json'),normalization_type='bounds')
        self.training_normalize=training_normalize
        self.trainable={k:p for k,p in self.policy.named_parameters() if p.requires_grad}
        self.snapshot={k:p.detach().cpu().clone().pin_memory() for k,p in self.trainable.items()}
        self.original_rng=dict(cpu=torch.get_rng_state().clone(),cuda=torch.cuda.get_rng_state().clone())
        self.model_id=21;self.horizon=50;self.action_mode='joint';self.action_width=14
        self.action_contract_id='aloha_joint14_absolute_physical';self.reader=Reader(self)
        self.initialization=dict(init_scope='vlm_only/native_random_head',base_vlm=str(CACHE/'models/evo_vlm'),
            exactly_saved_native_head=str(self.init_path),builder=str(CODE/'scripts/Evo1.py'),
            code_revision='5fd14b015013c4fd0aacf5f8f48f868ca9b870a2',
            recipe='XPolicyLab native full VLM/action-head AdamW1e-5 wd.001 with bias/norm exclusions; short constant LR',
            precision='FP32 CUDA master/moments; native accelerator BF16 autocast',
            normalization='published per-task bounds; native training zero-width mask; no aggregate fallback',
            label_recipe_difference='endpoint config lr6e-5 wd.0005; probe uses current XPolicyLab native training recipe',
            augmentation='native optional use_augmentation disabled for fixed probe; native defaults retain deterministic image preprocessing',
            native_generator_horizon=50,native_NFE=50,deployment_consumer_horizon=37,
            parameters=sum(p.numel() for p in self.trainable.values()),CPU_optimizer_offload=False)
        self.reset()
    def reset(self):
        self.optimizer=None
        with torch.no_grad():
            for k,p in self.trainable.items():p.copy_(self.snapshot[k],non_blocking=True);p.grad=None
        torch.cuda.synchronize();torch.set_rng_state(self.original_rng['cpu']);torch.cuda.set_rng_state(self.original_rng['cuda'])
        decay=[];clean=[]
        for name,p in self.trainable.items():
            (clean if name.endswith('bias') or '.bias' in name or p.ndim==1 or 'norm' in name.lower() else decay).append(p)
        self.optimizer=torch.optim.AdamW([dict(params=decay,weight_decay=.001),dict(params=clean,weight_decay=0.)],lr=1e-5,fused=True)
        self.scheduler=torch.optim.lr_scheduler.LambdaLR(self.optimizer,lambda _:1.)
    def stats(self,item,kind):
        task=item['metadata']['task_id'];key='robotwin_'+task
        if key not in self.normalizer.stats_map['aloha_joint']:raise KeyError(('native Evo per-task statistics',key))
        with torch.device('cuda'):
            return self.normalizer._get_stats_for('aloha_joint',key,kind)
    def normalize(self,value,item,kind,training=False):
        stats=self.stats(item,kind)
        if training:
            return self.training_normalize(None,value,stats,kind,self.normalizer.normalization_type,apply_zero_mask=kind=='action')
        return self.normalizer._normalize_tensor(value,stats,True)
    def expert(self,item):
        action=self.normalize(item['actions']['joint'][:50].cuda(),item,'action',True)
        return F.pad(action,(0,10))
    def physical(self,value,item):
        return self.normalizer._denormalize_tensor(value.float(),self.stats(item,'action'))[...,:14]
    def smooth(self,value):
        # CUDA float64 port of the released JSON-client smoothing, including
        # boundary renormalization. Native generation still runs all 50 slots.
        value=value.double();offsets=torch.arange(-4,5,device=value.device,dtype=torch.float64)
        kernel=torch.exp(-.5*offsets.square()/4);kernel/=kernel.sum()
        data=value.transpose(1,2);weights=kernel[None,None]
        padded=F.pad(data,(4,4));windows=padded.unfold(-1,9,1)
        numer=(windows*weights).sum(-1)
        valid=F.pad(torch.ones((1,1,value.shape[1]),device=value.device,dtype=torch.float64),(4,4)).unfold(-1,9,1)
        return (numer/(valid*weights).sum(-1)).transpose(1,2).float()
    def batch(self,items,training):
        if len(items)!=1:return [self.batch([item],training) for item in items]
        item=items[0]
        images=[F.interpolate(item['decoded_images'][cam].cuda()[None].float(),(448,448),mode='bilinear',align_corners=False)[0]/255
                for cam in ('cam_head','cam_left_wrist','cam_right_wrist')]
        state=F.pad(self.normalize(item['states']['joint'].cuda(),item,'state',training),(0,10))[None]
        mask=torch.zeros((1,50,24),device='cuda');mask[...,:14]=1
        return dict(images=[images],image_mask=torch.ones((1,3),device='cuda',dtype=torch.int32),prompt=[item['metadata']['instruction']],
            state=state,action_mask=mask,actions_gt=self.expert(item)[None] if training else None,item=item)
    def compute(self,batch,training):
        with torch.autocast('cuda',dtype=torch.bfloat16):
            tokens=self.policy.get_vl_embeddings(batch['images'],batch['image_mask'],batch['prompt'],False)
            output=self.policy(tokens,state=batch['state'],actions_gt=batch['actions_gt'] if training else None,action_mask=batch['action_mask'])
        if not training:return output.reshape(1,50,24)
        prediction,noise=output;target=(batch['actions_gt']-noise).reshape(1,-1);mask=batch['action_mask'].reshape(1,-1).to(prediction.dtype)
        return F.mse_loss((prediction*mask).float(),(target*mask).float())*mask.numel()/(mask.sum()+1e-8)
    @torch.no_grad()
    def predict(self,batch,seed=None,seeds=None):
        self.policy.eval();s=int((seeds or [seed])[0]);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
        return self.smooth(self.physical(self.compute(batch,False),batch['item']))

class Capture:
    prediction_type='forward_time_flow_derivative'
    def __init__(self,adapter,mid):self.adapter=adapter;self.core=adapter.policy.action_head;self.horizon=50;self.effective_width=14
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.calls=0;self.solver_witnesses=[];current={}
        project=self.core._project_actions
        def projected(x,embodiment):
            current['x']=x.detach().clone()
            if not self.noises:self.noises.append(current['x'].clone())
            return project(x,embodiment)
        self.core._project_actions=projected
        def norm(module,args,result):current['H']=result.detach().clone()
        def output(module,args,result):
            g=self.calls;x=current['x'];t=torch.tensor(g/50,device=x.device)
            self.nodes.append(dict(g=g,x=x,H=current['H'],Y=result.reshape(1,50,24).detach().clone(),t=t,alpha=t,sigma=1-t));self.calls+=1
        handles=[self.core.norm_out.register_forward_hook(norm),self.core.mlp_head.register_forward_hook(output)]
        try:
            yield self
            if self.calls!=50:raise RuntimeError('Evo complete native50 NFE')
            for a,b in zip(self.nodes,self.nodes[1:]):
                error=(b['x'][...,:14]-(a['x']+a['Y']*(1/50))[...,:14]).abs().max()
                if float(error)!=0:raise RuntimeError(('Evo original solver consumption',float(error)))
                self.solver_witnesses.append(dict(g=a['g'],actual_solver_max_abs=float(error),channels='native effective14; padded channels masked before next call'))
        finally:
            self.core._project_actions=project
            for h in handles:h.remove()
    def selected(self):return [self.nodes[g] for g in (0,24,49)]
    def effective(self,value):return value[...,:14]
    def clean_estimate(self,node):return node['x'].float()+(1-node['t'])*node['Y'].float()
    def native_to_physical(self,value,item):return self.adapter.physical(value,item)
    def expert_native(self,item):return self.adapter.expert(item)
    def oracle_checks(self):
        source=inspect.getsource(self.core.forward);tree=ast.parse(textwrap.dedent(source))
        statements=[n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='action_intermediate_seq' for t in n.targets)]
        algebra=compile(ast.fix_missing_locations(ast.Module(body=statements,type_ignores=[])),inspect.getsourcefile(self.core.forward),'exec')
        rows=[]
        for dtype in (torch.float32,torch.bfloat16):
            action=torch.rand((2,50,24),device='cuda',dtype=dtype)*2-1;noise=torch.rand_like(action)*2-1;t=torch.rand((2,1,1),device='cuda',dtype=dtype)
            scope=dict(actions_gt_seq=action,noise_seq=noise,t_broadcast=t);exec(algebra,{},scope)
            clean=scope['action_intermediate_seq'].float()+(1-t.float())*(action.float()-noise.float())
            error=(clean-action.float()).norm()/action.float().norm();tol=1e-5 if dtype==torch.float32 else .02
            if float(error)>tol:raise RuntimeError('Evo actual source interpolation oracle')
            rows.append(dict(model_id=21,dtype=str(dtype),relative_L2=float(error),passed=True,native_shape=[2,50,24],
                native_source=source,conversion='x+(1-t)*Y',tolerance_relative_L2=tol))
        return rows
    def generation_contract(self):
        return dict(model_id=21,actual_call_file=inspect.getsourcefile(self.core.get_action),actual_call_function='FlowmatchingActionHead.get_action',
            native_horizon=50,NFE=50,prediction_type=self.prediction_type,training_path='(1-t)*uniform_noise+t*actions; target=actions-noise',
            alpha='t',sigma='1-t',U_formula='x+(1-t)*Y',H_width=896,H_module='action_head.norm_out output',
            H_position='per-slot final norm before original global sequence pooling and MLP; architecture has globally coupled action projection',
            native_action_channels=24,effective_channels=list(range(14)),padding_channels=list(range(14,24)),
            source_checkpoint=str(self.adapter.init_path),base_identity='original InternVL3-1B truncated14layers plus persisted native random head',
            physical_decode='published native per-task bounds; full final R Gaussian smoothing CUDA float64; U pre-deployment smoothing',
            native_sampler_noise='original masked uniform[-1,1], not Gaussian',acceptance_status='native_capture')
