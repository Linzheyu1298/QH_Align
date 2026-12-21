#!/usr/bin/env python3
"""Replay the pinned USD articulation in CUDA."""
import argparse
import ast
import json
from pathlib import Path
import sys
import time
from . import storage as core
from .storage import CACHE, ROOT



def main(args):
    from pxr import Usd,UsdGeom,UsdPhysics
    source=CACHE/'renderer_inputs/pick_block_color/source_composition.usda'
    stage=Usd.Stage.Open(str(source))
    joints=[]
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.Joint):continue
        j=UsdPhysics.Joint(p)
        def anchor(i):
            pos=getattr(j,f'GetLocalPos{i}Attr')().Get();q=getattr(j,f'GetLocalRot{i}Attr')().Get()
            return dict(position=list(pos),quaternion_wxyz=[q.GetReal(),*q.GetImaginary()])
        row=dict(name=p.GetName(),path=str(p.GetPath()),type=p.GetTypeName(),
            body0=[str(v) for v in j.GetBody0Rel().GetTargets()],body1=[str(v) for v in j.GetBody1Rel().GetTargets()],
            anchor0=anchor(0),anchor1=anchor(1),attributes={a.GetName():str(a.Get()) for a in p.GetAttributes()},
            relationships={r.GetName():[str(v) for v in r.GetTargets()] for r in p.GetRelationships()})
        if p.IsA(UsdPhysics.RevoluteJoint):
            r=UsdPhysics.RevoluteJoint(p);row.update(axis=r.GetAxisAttr().Get(),limits_degrees=[r.GetLowerLimitAttr().Get(),r.GetUpperLimitAttr().Get()])
        joints.append(row)
    config=CACHE/'code/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark/benchmark/config/robot_init_states.py'
    tree=ast.parse(config.read_text());default=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='G2_DEFAULT_STATES' for t in n.targets))
    visibility=[]
    for p in stage.Traverse():
        if p.IsA(UsdGeom.Mesh):
            im=UsdGeom.Imageable(p)
            visibility.append(dict(path=str(p.GetPath()),visibility=str(im.ComputeVisibility()),purpose=str(im.ComputePurpose()),
                points=len(UsdGeom.Mesh(p).GetPointsAttr().Get() or [])))
    authored={str(p.GetPath()):[[float(v) for v in row] for row in UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())]
        for p in stage.Traverse() if p.GetPath().pathString.startswith('/genie/') and p.IsA(UsdGeom.Xform)}
    core.document('audit/render_preflight/source_robot_joint_contract.json',dict(source=str(source),joint_count=len(joints),joints=joints,
        source_init=default,source_init_code=str(config),source_authored_world_rows=authored,mesh_visibility=visibility))
    if args.inspect_only:
        print('source articulation and geometry recorded',len(joints),len(visibility),flush=True);return
    import torch
    device='cuda';dtype=torch.float64
    def t(v):return torch.tensor(v,device=device,dtype=dtype)
    def anchor(a):
        q=t(a['quaternion_wxyz']);q=q/q.norm();w,x,y,z=q.unbind()
        R=torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y))).reshape(3,3)
        m=torch.eye(4,device=device,dtype=dtype);m[:3,:3]=R;m[:3,3]=t(a['position']);return m
    for j in joints:j['_a0']=anchor(j['anchor0']);j['_a1inv']=torch.linalg.inv(anchor(j['anchor1']))
    roots={'/genie/base_link':t(authored['/genie/base_link']).T}
    edge=[j for j in joints if j['type'] in ('PhysicsFixedJoint','PhysicsRevoluteJoint') and j['body0'] and j['body1']]
    ordered=[];seen=set(roots)
    while edge:
        selected=[j for j in edge if j['body0'][0] in seen]
        if not selected:raise RuntimeError(('disconnected joint tree',[j['name'] for j in edge]))
        for j in selected:
            child=j['body1'][0]
            if child in seen:raise RuntimeError(('multiple kinematic parents',child))
            ordered.append(j);seen.add(child);edge.remove(j)
    q={}
    for j in joints:
        n=j['name']
        if j['type']=='PhysicsRevoluteJoint':q[n]=t(0.)
    for i,v in enumerate(default['body_state'],1):q[f'idx0{i}_body_joint{i}']=t(v)
    for i,v in enumerate(default['head_state'],1):q[f'idx1{i}_head_joint{i}']=t(v)
    for side,offset,base in [('l',0,20),('r',7,60)]:
        for i in range(1,8):q[f'idx{base+i}_arm_{side}_joint{i}']=t(default['init_arm'][offset+i-1])
    for side,base in [('l',30),('r',70)]:
        q[f'idx{base+1}_gripper_{side}_inner_joint1']=t(-default['init_hand'][0])
        q[f'idx{base+11}_gripper_{side}_outer_joint1']=t(default['init_hand'][0])
    def rotation(axis,angle):
        a=torch.zeros(3,device=device,dtype=dtype);a['XYZ'.index(axis)]=1
        z=torch.zeros((),device=device,dtype=dtype);x,y,v=a.unbind()
        K=torch.stack((z,-v,y,v,z,-x,-y,x,z)).reshape(3,3)
        m=torch.eye(4,device=device,dtype=dtype);m[:3,:3]=torch.eye(3,device=device,dtype=dtype)+angle.sin()*K+(1-angle.cos())*(K@K);return m
    def fk(values):
        out=dict(roots)
        for j in ordered:
            turn=rotation(j['axis'],values[j['name']]) if j['type']=='PhysicsRevoluteJoint' else torch.eye(4,device=device,dtype=dtype)
            out[j['body1'][0]]=out[j['body0'][0]]@j['_a0']@turn@j['_a1inv']
        return out
    loops=[j for j in joints if j['type']=='PhysicsSphericalJoint']
    passive=[j for j in joints if j['type']=='PhysicsRevoluteJoint' and 'gripper' in j['name'] and not j['name'].endswith('joint1')]
    unknown=torch.zeros(len(passive),device=device,dtype=dtype,requires_grad=True)
    low=t([j['limits_degrees'][0] for j in passive])*torch.pi/180;high=t([j['limits_degrees'][1] for j in passive])*torch.pi/180
    optimizer=torch.optim.LBFGS([unknown],lr=1,max_iter=150,tolerance_grad=1e-13,tolerance_change=1e-16,line_search_fn='strong_wolfe')
    def solve_values():
        angles=low+(high-low)*unknown.sigmoid()
        return dict(q,**{j['name']:angles[i] for i,j in enumerate(passive)})
    def residuals(world):
        return torch.stack([(world[j['body0'][0]]@j['_a0'])[:3,3]-(world[j['body1'][0]]@anchor(j['anchor1']))[:3,3] for j in loops])
    def closure():
        optimizer.zero_grad();values=solve_values();r=residuals(fk(values));loss=r.square().sum()+1e-14*torch.stack([values[j['name']] for j in passive]).square().sum();loss.backward();return loss
    optimizer.step(closure);values=solve_values();world=fk(values);errors=residuals(world)
    angles={n:float(v.detach()) for n,v in values.items()}
    result=dict(status='source_joint_pose_and_closed_loops_reconstructed',source=str(source),source_initialization=default,
        q_radians=angles,world_transforms_column={k:v.detach().tolist() for k,v in world.items()},
        closed_loop_residuals_m=errors.detach().tolist(),max_loop_anchor_distance_m=float(errors.norm(dim=1).max()),
        passive_solver='CUDA FP64 USD anchor closure with passive limits and rest-angle regularization',
        inner_gripper_mimic_rule='negative of outer active joint, bounded by source angular limits',
        physics_stepped=False,completed_unix=time.time())
    core.document('audit/render_preflight/source_robot_FK.json',result)
    print('actual source FK',len(world),'links; max loop closure m',result['max_loop_anchor_distance_m'],flush=True)
