"""Decode inference requests into CUDA observation items."""
from collections import OrderedDict
import json
from pathlib import Path
import msgpack
import torch
from . import ROOT


def decode_array(value):
    """Read the publisher's msgpack NumPy envelope using torch at the boundary."""
    if b'__npgeneric__' in value:return value[b'data']
    if b'__ndarray__' not in value:return value
    name=value[b'dtype'];name=name.decode() if isinstance(name,bytes) else name
    if name.startswith('>'):raise ValueError('native x86 request has an unexpected big-endian array')
    dtype={'f4':torch.float32,'f8':torch.float64,'i8':torch.int64,'i4':torch.int32,'i2':torch.int16,
           'u1':torch.uint8,'u2':torch.uint16,'b1':torch.bool}.get(name.lstrip('<|='))
    if dtype is None:raise ValueError('unregistered published array dtype: '+name)
    return torch.frombuffer(bytearray(value[b'data']),dtype=dtype).reshape(value[b'shape']).clone()


def load_request(path):return msgpack.unpackb(Path(path).read_bytes(),raw=False,object_hook=decode_array,strict_map_key=False)


def state_views(request,board):
    source=request['params']['states']
    arms=torch.as_tensor(source['arm_joint_states'],device='cuda',dtype=torch.float32).reshape(-1)
    grippers=torch.as_tensor(source['gripper_states'],device='cuda',dtype=torch.float32).reshape(-1)
    waist=torch.as_tensor(source['waist_joint_states'],device='cuda',dtype=torch.float32).reshape(-1)
    if (arms.numel(),grippers.numel(),waist.numel())!=(14,2,5):raise ValueError('recorded request differs from G2 joint/gripper/waist contract')
    if not all(bool(torch.isfinite(v).all()) for v in (arms,grippers,waist)):raise ValueError('actual native robot state has nonfinite values')
    raw21=torch.cat((arms,grippers,waist));raw16=raw21[:16]
    result={'joint':raw21 if board=='manip' else raw16,'coliseum16':raw16,'coliseum21':raw21}
    ee=source.get('end_pose') or {}
    if 'arm_base_link' in ee:
        values=[]
        for i,name in enumerate(('left_arm','right_arm')):
            pose=ee['arm_base_link'][name];q=pose['orientation']
            values.extend(pose['position']);values.extend([q[3],q[0],q[1],q[2]]);values.append(float(grippers[i]))
        result['ee']=torch.tensor(values,device='cuda',dtype=torch.float32)
    return result


class NativeRequestObservations:
    CAMERAS={'cam_head':'head','cam_left_wrist':'hand_left','cam_right_wrist':'hand_right'}
    def __init__(self,rows,need_history=False):
        if need_history:raise ValueError('reset-frame source has no pre-reset trajectory history')
        self.rows=list(rows);self.cache=OrderedDict()
    def __len__(self):return len(self.rows)
    def metadata(self,index):return dict(self.rows[index])
    def __getitem__(self,index):
        row=self.rows[index];key=row['observation_id']
        if key in self.cache:self.cache.move_to_end(key);return self.cache[key]
        path=Path(row['native_request']);path=path if path.is_absolute() else ROOT/path
        request=load_request(path);params=request['params']
        if params['prompt']!=row['instruction']:raise ValueError('actual native prompt differs from frozen observation row')
        states=state_views(request,row['board'])
        from torchvision.io import decode_jpeg
        images={}
        for target,source in self.CAMERAS.items():
            image=params['images'][source]
            if image['encoding']!='JPEG':raise ValueError('actual image encoding differs from native JPEG contract')
            pixels=decode_jpeg(torch.frombuffer(bytearray(image['image_data']),dtype=torch.uint8),device='cuda')
            if list(pixels.shape)!=[3,image['height'],image['width']]:raise ValueError('actual decoded camera dimensions differ')
            images[target]=pixels
        metadata=dict(row,evaluation_seed=0,source_action_contract='reset-frame observation only; no demonstrated future commands',
            source_state_contract='expected joint14, gripper2, waist5',native_state_width=21)
        item=dict(metadata=metadata,row=dict(row,task_text=params['prompt']),states=states,actions={},state_chunks={},decoded_images=images,
            native_G2_state21=states['coliseum21'],native_history_images=[],decoded_context_images={})
        self.cache[key]=item
        while len(self.cache)>2:self.cache.popitem(last=False)
        return item
    def __iter__(self):
        for i in range(len(self)):yield self[i]
    def close(self):self.cache.clear()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
