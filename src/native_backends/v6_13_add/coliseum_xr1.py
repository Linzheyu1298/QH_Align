"""G2 joint16 graph with independent R0 state normalization."""
import importlib.util
import json

import torch

from . import ROOT, PARENT, TMP_ROOT
from native_backends.v6_13 import coliseum_xr1 as inherited


SOURCE_REVISION = '7d71de2620b456263f34767981a4a0a600a1aca1'
PROFILE_REVISION = 'xr1_author_G2_joint16_rebuilt_R0_state.1'


def author_images(item):
    from PIL import Image
    from native_backends.v6_12.generation_target.xr1 import CODE
    path = CODE/'mibot/utils/io.py'
    spec = importlib.util.spec_from_file_location('_coliseum_original_xr1_io', path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    # Use PIL bicubic resize to match publisher preprocessing.
    return [source.resize_image(Image.fromarray(
        item['decoded_images'][name].permute(1,2,0).contiguous().cpu().numpy()))
        for name in ('cam_head','cam_left_wrist','cam_right_wrist')]


class Native(inherited.Native):
    def __init__(self, mid=16, bench='robocoliseum', board='spatial'):
        if mid != 16 or bench != 'robocoliseum' or board not in ('spatial', 'robust', 'manip'):
            raise ValueError('XR1 reconstructed joint16 target-board profile required')
        norm_board = 'instruction' if board == 'robust' else board
        path = ROOT/f'manifest/coliseum_xr1_norm_{norm_board}_values.json'
        norm = json.loads(path.read_text())
        if norm['status'] != 'ready' or not norm['source_episode_disjoint_from_all_queries']:
            raise ValueError('XR1 source-independent frozen normalization is required')
        previous = inherited.ROOT
        inherited.ROOT = PARENT
        try:
            # Reuse the G2 network and source-key layout.
            super().__init__(mid, bench, board='instruction')
        finally:
            inherited.ROOT = previous
        self.board = board
        self.stats = {key: torch.tensor(norm['stats'][key], device='cuda', dtype=torch.float32)
                      for key in ('q01', 'q99')}
        if any(value.shape != (1, 60) for value in self.stats.values()):
            raise ValueError('XR1 native state quantiles require shape1x60')
        self.profile = dict(self.profile, board=board, status='reconstructed_generic_G2_profile',
                            profile_revision=PROFILE_REVISION, original_published_profile=False,
                            reconstructed_state_norm=norm, source_config_is_instruction_only=True)
        updates = dict(
            board=board, input_profile=self.profile, input_profile_revision=PROFILE_REVISION,
            fixed_statistics_source=str(path), state_statistics_source=str(path),
            normalization='author G2 joint16 packed60; original all-frame linearq01/q99 and round6 export; clipped[-1,1]; only state stats consumed by formal forward',
            normalization_reconstructed=True, published_original_norm=False,
            native_profile_identity='author G2 joint16 input graph with independently reconstructed target-board R0 state quantiles',
            label_profile_alignment='generic G2 joint16 profile',
            label_profile_approximation=True,
            original_published_profile=False, source_episode_disjoint_from_all_queries=True,
            input_recipe_source_revision=SOURCE_REVISION,
            action_statistics_used_by_formal_forward=False,
            action_statistics_retained=False,
            output_coordinate_space='normalized60 native model space; no physical-action MSE',
            native_output_mask_origin='unchanged complete author G2 ACTION_PARTS, including original waist/base channels',
            state_waist_handling='author compose_state has no waist channels; no new channel or arbitrary waist truncation',
            execution_waist_policy='author G2 infer/to_result sends only arms and effectors; original waist/base held; complete native60 and ACTION_PARTS retained',
            execution_waist_evidence='billamiable geniesim/xr1_policy.py infer() and to_result(); geniesim/lerobot_to_xr1.py zero waist/base conversion',
            image_processing='unchanged author PIL resize_image bicubic; original fast processor arithmetic on CUDA',
        )
        self.identity.update(updates)
        self.initialization.update(updates)
        self.contract.update(updates)

    def encoded_state(self,item):
        raw=item['states']['joint'].to(device='cuda',dtype=torch.float32)
        if raw.numel() not in (16,21):
            raise ValueError('G2 named arm14/gripper2 with optional body5 required')
        if raw.numel()==21 and self.board!='manip':
            raise ValueError('body5 source representation is specific to manipulation O')
        # Matches XR1Policy.robot_state(): arm_joint_states and gripper_states.
        arm_grip=torch.cat((raw[:14],raw[14:16]))
        state=torch.zeros((1,60),device='cuda',dtype=torch.float32)
        state[0,:16]=arm_grip.index_select(-1,self.order)
        lo,hi=self.stats['q01'],self.stats['q99'];valid=hi>lo
        normalized=torch.zeros_like(state)
        normalized[valid]=2*(state[valid]-lo[valid])/(hi[valid]-lo[valid]+1e-6)-1
        return normalized.clamp(-1,1)[None]

    def make_batch(self, item):
        if item['metadata'].get('board') != self.board:
            raise ValueError('XR1 observation board differs from reconstructed profile')
        value = self.processor.apply_chat_template(
            [self.module.messages(item['metadata']['instruction'], author_images(item))],
            tokenize=True, return_dict=True, return_tensors='pt', padding=True,
            images_kwargs={'do_resize':False, 'device':'cuda:0'})
        batch = {key: value.cuda() if isinstance(value,torch.Tensor) else value
                 for key,value in dict(value).items()}
        mask = torch.zeros((1,30,60), device='cuda', dtype=torch.bool)
        mask[:,:,self.effective] = True
        batch.update(state=self.encoded_state(item),
                     action=torch.zeros((1,30,60),device='cuda',dtype=torch.bfloat16),
                     action_mask=mask)
        return batch
