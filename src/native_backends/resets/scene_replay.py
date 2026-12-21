"""CUDA articulation replay of the publisher USD joint-anchor contract."""
import torch


def tensor(value):return torch.tensor(value,device='cuda',dtype=torch.float64)


def quaternion_matrix(q):
    q=q/q.norm(dim=-1,keepdim=True);w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(q.shape[:-1]+(3,3))


def matrix_quaternion(matrix):
    r=matrix[:3,:3];m00,m01,m02,m10,m11,m12,m20,m21,m22=r.flatten().unbind()
    a=torch.stack((1+m00+m11+m22,1+m00-m11-m22,1-m00+m11-m22,1-m00-m11+m22)).clamp_min(0).sqrt()
    candidates=torch.stack((torch.stack((a[0]**2,m21-m12,m02-m20,m10-m01)),
        torch.stack((m21-m12,a[1]**2,m10+m01,m02+m20)),torch.stack((m02-m20,m10+m01,a[2]**2,m12+m21)),
        torch.stack((m10-m01,m20+m02,m21+m12,a[3]**2))))/(2*a.clamp_min(.1)[:,None])
    q=candidates[a.argmax()];return q/q.norm()


def transform(position,quaternion):
    m=torch.eye(4,device='cuda',dtype=torch.float64);m[:3,:3]=quaternion_matrix(tensor(quaternion));m[:3,3]=tensor(position);return m


def axis_rotation(axis,angle):
    a=torch.zeros(3,device='cuda',dtype=torch.float64);a['XYZ'.index(axis)]=1
    z=torch.zeros((),device='cuda',dtype=torch.float64);x,y,v=a.unbind()
    K=torch.stack((z,-v,y,v,z,-x,-y,x,z)).reshape(3,3)
    m=torch.eye(4,device='cuda',dtype=torch.float64);m[:3,:3]+=angle.sin()*K+(1-angle.cos())*(K@K);return m


class ArticulationReplay:
    def __init__(self,contract,calibration):
        self.contract=contract;self.calibration=calibration;self.edges=[]
        waiting=[j for j in contract['joints'] if j['type'] in ('PhysicsFixedJoint','PhysicsRevoluteJoint') and j['body0'] and j['body1']]
        seen={'/genie/base_link'}
        while waiting:
            eligible=[j for j in waiting if j['body0'][0] in seen]
            if not eligible:raise RuntimeError('disconnected source articulation')
            for j in eligible:
                a=j['anchor0'];b=j['anchor1']
                self.edges.append((j,transform(a['position'],a['quaternion_wxyz']),torch.linalg.inv(transform(b['position'],b['quaternion_wxyz']))))
                seen.add(j['body1'][0]);waiting.remove(j)

    def forward(self,base_pose,arm_noise=None):
        q={k:tensor(v) for k,v in self.calibration['q_radians'].items()}
        if arm_noise is not None:
            for side,offset,index in [('l',0,20),('r',7,60)]:
                for i in range(1,8):q[f'idx{index+i}_arm_{side}_joint{i}']+=arm_noise[offset+i-1]
        original=tensor(self.contract['source_authored_world_rows']['/genie/base_link']).T
        oldbase=transform([-.71,0,0],[1,0,0,0]);newbase=transform(base_pose['position'],base_pose['quaternion'])
        world={'/genie/base_link':newbase @ torch.linalg.inv(oldbase)@original}
        for j,a,b in self.edges:
            rotation=axis_rotation(j['axis'],q[j['name']]) if j['type']=='PhysicsRevoluteJoint' else torch.eye(4,device='cuda',dtype=torch.float64)
            world[j['body1'][0]]=world[j['body0'][0]]@a@rotation@b
        return world,q


def euler_xyz_degrees(values):
    r=torch.eye(4,device='cuda',dtype=torch.float64)
    for axis,angle in zip('XYZ',tensor(values)*torch.pi/180):r=axis_rotation(axis,angle)@r
    return r
