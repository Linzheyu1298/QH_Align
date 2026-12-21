from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""One pristine SmolVLA graph with each task's published frozen14D processor."""
from contextlib import contextmanager
import json
import torch
from . import ROOT,TMP_ROOT

BASE=str(_assets/'shared/assets/weights/SmolVLA/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6')
VLM=str(_assets/'shared/assets/smol_vlm_config/7b375e1b73b11138ff12fe22c8f2822d8fe03467')
PROFILES=TMP_ROOT/'dojo/smol_processors'

class Capture:
    def __init__(self,owner):
        self.owner=owner;self.horizon=50;self.nodes=[];self.noises=[]
        self.layers=None
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.x=None;self.t=None;self.H=None
        model=self.owner.policy.model;denoise=model.denoise_step;randn=torch.randn
        def step(*args,**kwargs):
            self.x=kwargs['x_t'].detach().clone();self.t=kwargs['timestep'].detach().clone()
            return denoise(*args,**kwargs)
        def draw(*args,**kwargs):
            value=randn(*args,**kwargs)
            if value.ndim==3 and list(value.shape[-2:])==[50,32]:self.noises.append(value.detach().clone())
            return value
        def head(module,args):self.H=args[0].detach().clone()
        def output(module,args,value):self.nodes.append(dict(g=len(self.nodes),x=self.x,t=self.t,H=self.H,Y=value.detach().clone()))
        handles=[model.action_out_proj.register_forward_pre_hook(head),model.action_out_proj.register_forward_hook(output)]
        model.denoise_step=step;torch.randn=draw
        try:yield self
        finally:
            model.denoise_step=denoise;torch.randn=randn
            for handle in handles:handle.remove()
    def clean_estimate(self,node):return node['x'].float()-node['t'].float().reshape(-1)[0]*node['Y'].float()

class Native:
    def __init__(self,mid=6,bench='robodojo',board=None):
        if mid!=6 or bench!='robodojo' or board is not None:raise ValueError('Smol Dojo base profile required')
        from native_backends.v6_12.smol import native_imports
        Config,Policy,make_processors=native_imports()
        from safetensors.torch import load_model
        receipt=json.loads((ROOT/'manifest/dojo_smol_processors.json').read_text())
        task=sorted(receipt['selected'])[0];config=Config.from_pretrained(PROFILES/task,local_files_only=True)
        config.device='cuda:0';config.vlm_model_name=VLM;config.load_vlm_weights=False;config.compile_model=False
        self.policy=Policy(config);self.policy.model.vlm_with_expert.vlm.to(dtype=torch.bfloat16)
        missing,unexpected=load_model(self.policy,BASE+'/model.safetensors',strict=True,device='cpu')
        if missing or unexpected:raise RuntimeError('pristine Smol full restore mismatch')
        self.policy.cuda().eval().requires_grad_(False)
        self.make_processors=make_processors;self.processors={};self.config=config
        self.mid=mid;self.bench=self.benchmark=bench;self.adapter=self;self.model=self.policy
        self.checkpoint=BASE+'/model.safetensors';self.init_path=BASE
        self.init_scope='action_pretrained_base: SmolVLA (500 tensors) with task-specific input processors'
        self.hidden=Capture(self);self._prepared_observation_id=None;self._prepared=None
        self.contract=dict(model_id=mid,benchmark=bench,base_stage='action_pretrained_base',native_horizon=50,native_action_channels=32,
            effective_channels=list(range(14)),padding_channels=list(range(14,32)),H_width=720,
            H_module='model.action_out_proj input',H_position='actual normalized expert suffix output converted to FP32 immediately before original affine32 projection',
            NFE=config.num_steps,prediction_type='flow_derivative',time_direction='noise1_to_clean0',alpha='1-t',sigma='t',U_formula='x-t*Y',
            complete_Q='actual original CUDA Gaussian[1,50,32], entire original horizon and channels',requires_history=False,
            source_checkpoint=self.checkpoint,source_revision='5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6',
            processor_source_revision=receipt['source_revision'],processor_evidence=str(ROOT/'manifest/dojo_smol_processors.json'),
            task_processor_count=receipt['task_count'],neural_policy_units=1,zero_training_updates=True,
            normalization='published 14D state/action processor from the per-task run',
            input='current three RGB cameras, absolute joint14 state, original native language tokenizer/resize/padding',
            precision='original VLM BF16 and FP32 action expert',missing_keys=list(missing),unexpected_keys=list(unexpected))
        

    def prepare(self,item):
        key=item['metadata']['observation_id'];task=item['metadata']['task_id']
        if key==self._prepared_observation_id:return self._prepared
        if task not in self.processors:
            self.processors[task]=self.make_processors(self.config,pretrained_path=PROFILES/task,
                preprocessor_overrides={'device_processor':{'device':'cuda:0'},'rename_observations_processor':{'rename_map':{}},'tokenizer_processor':{'tokenizer_name':VLM}},
                postprocessor_overrides={'device_processor':{'device':'cuda:0'}})
        pre,_=self.processors[task]
        batch={'observation.state':item['states']['joint'].detach().float().cuda()[None],
               'task':[str(item['metadata']['instruction'])]}
        for camera,name in [('cam_head','camera1'),('cam_left_wrist','camera2'),('cam_right_wrist','camera3')]:
            batch['observation.images.'+name]=item['decoded_images'][camera].detach().float().cuda()[None]/255.
        self._prepared_observation_id=key;self._prepared=pre(batch)
        return self._prepared

    def run(self,item,seed,capture=True):
        batch=self.prepare(item);self.policy.reset();torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
        with torch.no_grad():
            if capture:
                with self.hidden.capture():value=self.policy.predict_action_chunk(dict(batch),noise=None)
            else:value=self.policy.predict_action_chunk(dict(batch),noise=None)
        self.last_native_output=value.detach().clone()
        return value,{},list(self.hidden.nodes),list(self.hidden.noises)
