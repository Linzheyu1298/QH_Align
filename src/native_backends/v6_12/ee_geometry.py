"""FP64 X5 forward kinematics and intrinsic SO(3) pose errors."""
import math
import torch


TRANSFORM_ID='arx_x5_link6_scene_xyz_m_so3_rad_v1'


def normalize_quaternion(q):
    norm=torch.linalg.vector_norm(q,dim=-1,keepdim=True)
    assert bool(torch.isfinite(q).all()) and bool((norm>1e-12).all()),'invalid saved quaternion'
    return q/norm


def multiply(a,b):
    aw,av=a[...,:1],a[...,1:];bw,bv=b[...,:1],b[...,1:]
    return torch.cat((aw*bw-(av*bv).sum(-1,keepdim=True),
                      aw*bv+bw*av+torch.linalg.cross(av,bv,dim=-1)),-1)


def rotate(q,v):
    qv=q[...,1:];t=2*torch.linalg.cross(qv,v,dim=-1)
    return v+q[...,:1]*t+torch.linalg.cross(qv,t,dim=-1)


def canonical(q):
    q=normalize_quaternion(q)
    # At exactly pi, use the largest axis component to choose an equivalent
    # quaternion sign. This affects the stored representative, not distance.
    pivot=q[...,1:].gather(-1,q[...,1:].abs().argmax(-1,keepdim=True))
    sign=torch.where(q[...,:1]!=0,q[...,:1],pivot)
    return torch.where(sign<0,-q,q)


def rotation_vector(q):
    q=canonical(q);angle=2*torch.atan2(torch.linalg.vector_norm(q[...,1:],dim=-1),q[...,0])
    return q[...,1:]*(2/torch.sinc(angle/(2*math.pi)))[...,None]
