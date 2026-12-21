"""Author StarVLA graphs: pristine Qwen3VL plus original seed42 action modules."""
from contextlib import contextmanager
import json
import sys
import torch
from . import ROOT,TMP_ROOT

SOURCE=TMP_ROOT/'dojo/source/XPolicyLab/policy/StarVLA/source_starvla'
QWEN=TMP_ROOT/'assets/qwen3vl4b'
REVISION='6baccd57ff958570d0db1588370289ee36c8bb70'
QWEN_REVISION='ebb281ec70b05090aa6165b016eac8ec08e71b17'


class Capture:
    def __init__(self,owner):
        self.owner=owner;self.horizon=50;self.nodes=[];self.noises=[];self.layers=None
    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.x=None;self.t=None;self.H=None
        action=self.owner.policy.action_model;randn=torch.randn
        def draw(*args,**kwargs):
            value=randn(*args,**kwargs)
            if list(value.shape)==[1,50,14]:self.noises.append(value.detach().clone())
            return value
        def inputs(module,args):
            self.x=args[0].detach().clone();self.t=args[1].detach().float().clone()/1000.
        def head(module,args):self.H=args[0][:,-50:].detach().clone()
        def output(module,args,value):
            self.nodes.append(dict(g=len(self.nodes),x=self.x,t=self.t,H=self.H,Y=value[:,-50:].detach().clone()))
        handles=[action.action_encoder.register_forward_pre_hook(inputs),
                 action.action_decoder.layer2.register_forward_pre_hook(head),
                 action.action_decoder.layer2.register_forward_hook(output)]
        torch.randn=draw
        try:yield self
        finally:
            torch.randn=randn
            for handle in handles:handle.remove()
    def clean_estimate(self,node):
        return node['x'].float()+(1-node['t'].float().reshape(-1)[0])*node['Y'].float()


class Native:
    def __init__(self,mid,bench='robodojo',board=None):
        if mid not in (46,47) or bench!='robodojo' or board is not None:
            raise ValueError('StarVLA native Dojo46/47 required')
        sys.path.insert(0,str(SOURCE))
        from omegaconf import OmegaConf
        from transformers import Qwen3VLForConditionalGeneration
        from starVLA.model.framework.VLM4A.QwenPI_v3 import Qwen_PI_v3
        from starVLA.model.framework.VLM4A.QwenGR00T import Qwen_GR00T
        from deployment.model_server import policy_norm_processor as norm_module
        self.mid=mid;self.bench=self.benchmark=bench;self.variant='pi_v3' if mid==46 else 'groot'
        profile=TMP_ROOT/'dojo/starvla_profiles'/self.variant
        config=OmegaConf.load(profile/'config.yaml')
        pristine_alias=TMP_ROOT/'dojo/Qwen3-VL-4B-Instruct'
        if not pristine_alias.exists():pristine_alias.symlink_to(QWEN,target_is_directory=True)
        config.framework.qwenvl.base_vlm=str(pristine_alias)
        # Source QWen3.py itself forces SDPA regardless of the configuration.
        cls=Qwen3VLForConditionalGeneration;loader=cls.from_pretrained
        descriptor=cls.__dict__.get('from_pretrained');loading={}
        def checked(*args,**kwargs):
            kwargs['local_files_only']=True
            value,info=loader(*args,**kwargs,output_loading_info=True)
            loading.update({k:sorted(v) if isinstance(v,set) else v for k,v in info.items()})
            if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
                raise RuntimeError('pristine Qwen restore differs: '+str(info))
            return value
        cls.from_pretrained=checked
        torch.manual_seed(42);torch.cuda.manual_seed_all(42)
        try:self.policy=(Qwen_PI_v3 if mid==46 else Qwen_GR00T)(config)
        finally:
            if descriptor is None:del cls.from_pretrained
            else:cls.from_pretrained=descriptor
        random_keys=[dict(key=k,shape=list(v.shape),dtype=str(v.dtype),numel=v.numel())
                     for k,v in self.policy.state_dict().items() if not k.startswith('qwen_vl_interface.model.')]
        # Author setup_eval_policy_server.sh passes --use_bf16 to the native wrapper.
        self.policy.to(dtype=torch.bfloat16,device='cuda').eval().requires_grad_(False)
        original_metadata=norm_module.read_mode_config
        model_cfg=OmegaConf.to_container(config,resolve=True)
        stats=json.loads((profile/'dataset_statistics.json').read_text())
        norm_module.read_mode_config=lambda _: (model_cfg,stats)
        try:self.processor=norm_module.PolicyNormProcessor(str(profile),unnorm_key='arx_x5')
        finally:norm_module.read_mode_config=original_metadata
        self.adapter=self;self.model=self.policy;self.hidden=Capture(self)
        self.checkpoint=str(QWEN);self.init_path=QWEN
        self.init_scope='native_new_action_head: Qwen3-VL-4B with seed-42 action/head/projector modules'
        self._prepared_observation_id=None;self._prepared=None;self._encoded=None
        self.contract=dict(model_id=mid,benchmark=bench,base_stage='native_new_action_head',
            native_horizon=50,native_action_channels=14,effective_channels=list(range(14)),padding_channels=[],
            H_width=1024,H_module='action_model.action_decoder.layer2 input; last50 actual action tokens',
            H_position='original action decoder layer1 and ReLU, immediately before original final affine14 projection',
            NFE=4,prediction_type='flow_derivative',time_direction='noise0_to_clean1',alpha='t',sigma='1-t',U_formula='x+(1-t)*Y',
            complete_Q='actual original CUDA BF16 Gaussian[1,50,14]; entire50step horizon and14channels',
            source_revision=REVISION,source_checkpoint=str(QWEN),source_weight_revision=QWEN_REVISION,
            action_initialization_seed=42,action_initialization='framework constructor random initialization for non-Qwen modules',
            target_neural_parameters_loaded=False,normalization='PolicyNormProcessor with published arx_x5 q99 statistics (14 channels)',
            input='original three RGB camera cv2.INTER_AREA224 resize, native PIL/training resize/tokenizer, normalized absolute14 state; PIv3 native256bin state-language injection, GR00T native state MLP',
            precision='author --use_bf16 entire native framework; original Qwen interface forces SDPA',requires_history=False)
        

    def prepare(self,item):
        key=item['metadata']['observation_id']
        if key==self._prepared_observation_id:return self._prepared
        import cv2
        images=[cv2.resize(item['decoded_images'][camera].detach().cpu().permute(1,2,0).contiguous().numpy(),(224,224),interpolation=cv2.INTER_AREA)
                for camera in ('cam_head','cam_left_wrist','cam_right_wrist')]
        raw_state=item['states']['joint'].detach().cpu().float()[None].numpy()
        state=self.processor.apply_state(raw_state)
        self._prepared=[dict(image=images,lang=str(item['metadata']['instruction']),state=state)]
        self._prepared_observation_id=key;self._encoded=None
        return self._prepared

    @contextmanager
    def encoded_prefix(self,enabled):
        if not enabled:yield;return
        module=self.policy if self.mid==46 else self.policy.qwen_vl_interface
        name='_encode_vl_hidden_states' if self.mid==46 else 'forward'
        original=getattr(module,name)
        def cached(*args,**kwargs):
            if self._encoded is None:self._encoded=original(*args,**kwargs)
            return self._encoded
        setattr(module,name,cached)
        try:yield
        finally:setattr(module,name,original)

    def run(self,item,seed,capture=True):
        examples=self.prepare(item);torch.manual_seed(int(seed));torch.cuda.manual_seed_all(int(seed))
        with torch.no_grad(),self.encoded_prefix(capture):
            if capture:
                with self.hidden.capture():value=self.policy.predict_action(examples=examples)
            else:value=self.policy.predict_action(examples=examples)
        output=torch.as_tensor(value['normalized_actions'],device='cuda').clone()
        self.last_native_output=output
        return output,{},list(self.hidden.nodes),list(self.hidden.noises)
