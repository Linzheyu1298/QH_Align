from native_backends.layout import ROOT as _assets, REPO_ROOT as _repo
"""GR1.7 unchanged action base, published board-specific G2 input profiles."""
import json
from pathlib import Path
import re
import torch
import torch.nn.functional as F

CACHE=Path(str(_assets/'paired'))

class Native:
    def __init__(self,mid=5,bench='robocoliseum',board='instruction'):
        if mid!=5 or bench!='robocoliseum':raise ValueError('GR1.7 G2 profile only')
        from ..core import bootstrap
        bootstrap()
        from native_backends.v6_12.groot import GrootBranch
        import safetensors.torch as safe
        original=safe.load_file
        def pread(*a,**kw):kw['backend']='pread';return original(*a,**kw)
        safe.load_file=pread
        try:self.branch=GrootBranch('base',CACHE/'models/gr17_coliseum_instruction_and_robust_recipe',microbatch=1,install=False)
        finally:safe.load_file=original
        self.policy=self.branch.policy.eval().requires_grad_(False)
        self.processor=self.branch.processor;self.model=self.policy;self.adapter=self
        self.checkpoint=str(self.branch.init_path);self.init_path=self.branch.init_path
        self.native_head_horizon=40;self.horizon=16;self.action_width=16
        self.initialization=dict(self.branch.initialization)
        self.init_scope='action_pretrained_base: GR00T-N1.7 (category 10 head) with G2 input profile'
        self.initialization.update(init_scope=self.init_scope,target_weights_loaded=False,low_rank_installed=False)
        self.profiles={}
        for profile_board in ('instruction_and_robust','spatial','manipulation'):
            root=CACHE/'models'/f'gr17_coliseum_{profile_board}_recipe'
            cfg=json.loads((root/'processor_config.json').read_text())['processor_kwargs']
            modality=cfg['modality_configs']['new_embodiment'];stats=json.loads((root/'statistics.json').read_text())['new_embodiment']
            category=json.loads((root/'embodiment_id.json').read_text())['new_embodiment']
            if category!=10 or modality['video']['delta_indices']!=[0] or cfg['max_state_dim']!=132:raise RuntimeError('GR G2 profile identity')
            keys=modality['state']['modality_keys']
            low=torch.cat([torch.tensor(stats['state'][key]['q01'],device='cuda',dtype=torch.float64) for key in keys])
            high=torch.cat([torch.tensor(stats['state'][key]['q99'],device='cuda',dtype=torch.float64) for key in keys])
            self.profiles[profile_board]=dict(root=root,config=cfg,modality=modality,state_low=low,state_high=high,embodiment=category,state_keys=keys,width=low.numel())
        self.active_board=self.board_name(board)
        active=self.profiles[self.active_board];self.action_width=active['width']
        from native_backends.v6_12.generation_target.native_capture import GrootGenerationCapture
        self.hidden=GrootGenerationCapture(self,mid);self.hidden.effective_width=self.action_width
        self.mid=mid;self.bench=bench;self._prepared={}
        self.contract=self.hidden.generation_contract()
        self.contract.update(model_id=mid,benchmark=bench,base_stage='action_pretrained_base',native_horizon=40,native_action_channels=132,effective_channels=list(range(16)),padding_channels=list(range(16,132)),valid_target_steps=16,H_width=1536,H_module='action_head.model.proj_out_2 input',source_checkpoint=self.checkpoint,normalization='each board official G2 state q01/q99 in source order, clip; no Dojo/Twin statistics',camera_order=['cam_head','cam_left_wrist','cam_right_wrist'],native_category_id=10,board_specific_profiles=True,last_native_output_identity='normalized_native_action40x132',profile_details={b:dict(path=str(p['root']),state_keys=p['state_keys'],width=p['width'],video=p['modality']['video'],action=p['modality']['action']) for b,p in self.profiles.items()})
        self.contract.update(effective_channels=list(range(self.action_width)),padding_channels=list(range(self.action_width,132)),active_board=self.active_board)
        
    @staticmethod
    def board_name(board):
        return {'instruction':'instruction_and_robust','robustness':'instruction_and_robust','robust':'instruction_and_robust','manip':'manipulation'}.get(board,board)
    def batch(self,item):
        metadata=item['metadata'];board=self.board_name(metadata.get('board',self.active_board))
        if board!=self.active_board:raise RuntimeError(('GR board profile frozen before first call',self.active_board,board))
        p=self.profiles[board];key=(board,metadata.get('observation_id',metadata.get('source_query_id')))
        if key in self._prepared:return self._prepared[key]
        from PIL import Image
        from gr00t.model.gr00t_n1d7.image_augmentations import apply_with_replay
        # The original image transform is retained byte-for-byte. NumPy serves
        # only the native Albumentations/PIL image representation boundary.
        pictures=[Image.fromarray(item['decoded_images'][cam].byte().cpu().permute(1,2,0).contiguous().numpy()) for cam in ('cam_head','cam_left_wrist','cam_right_wrist')]
        pictures,_=apply_with_replay(self.branch.eval_images,pictures)
        pictures=[Image.fromarray(v.permute(1,2,0).contiguous().numpy()) for v in pictures]
        language=re.sub(r'[^\w\s]','',metadata['instruction'].lower())
        messages=[{'role':'user','content':[*[dict(type='image',image=picture) for picture in pictures],dict(type='text',text=language)]}]
        prompt=self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
        encoded=self.processor(text=[prompt],images=pictures,return_tensors='pt',padding=True)
        out={k:v.to('cuda',dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) for k,v in encoded.items()}
        raw=item['states']['joint'].float().cuda()
        if board=='manipulation' and raw.numel()==21 and p['width']==17:
            raw=raw[torch.tensor(list(range(16))+[20],device=raw.device)]
        if raw.numel()!=p['width']:raise RuntimeError(('G2 actual state width',board,raw.numel(),p['width']))
        low,high=p['state_low'],p['state_high'];valid=~torch.isclose(low,high,rtol=1e-5,atol=1e-8)
        fraction=((raw.double()-low)/torch.where(valid,high-low,1)).to(raw.dtype)
        normalized=torch.where(valid,2*fraction-1,0).clamp(-1,1)
        out['state']=F.pad(normalized,(0,132-p['width']))[None,None].to(torch.bfloat16)
        out['embodiment_id']=torch.tensor([10],device='cuda',dtype=torch.long)
        valid_steps=len(p['modality']['action']['delta_indices'])
        out['action_mask']=F.pad(torch.ones((1,valid_steps),device='cuda'),(0,40-valid_steps)).to(torch.bfloat16)
        self._prepared={key:out};return out
    def run(self,item,seed,capture=True):
        from native_backends.v6_12.groot import fixed_window_noise
        self.last_native_output=None;batch=self.batch(item)
        with torch.no_grad(),fixed_window_noise([int(seed)]):
            if capture:
                with self.hidden.capture():out=self.policy.get_action(batch)
            else:out=self.policy.get_action(batch)
        self.last_native_output=out.action_pred.detach().clone()
        return None,{},list(self.hidden.nodes),list(self.hidden.noises)
