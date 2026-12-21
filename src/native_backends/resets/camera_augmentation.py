"""CUDA port of the publisher camera-augmentation transforms (uses a CUDA RNG stream)."""
import torch
import torch.nn.functional as F


class CameraAugmentation:
    def __init__(self,seed):self.rng=torch.Generator(device='cuda').manual_seed(seed);self.events={}
    def rand(self,shape=()):return torch.rand(shape,device='cuda',generator=self.rng)
    def integer(self,low,high,shape=()):return torch.randint(low,high,shape,device='cuda',generator=self.rng)
    def choose(self,values):return values[int(self.integer(0,len(values)))]

    def blur(self,x,sigma):
        radius=int(4*sigma+.5);t=torch.arange(-radius,radius+1,device='cuda',dtype=x.dtype)
        weights=torch.exp(-.5*(t/sigma).square());weights/=weights.sum()
        def indices(n):
            v=torch.arange(-radius,n+radius,device='cuda')%(2*n)
            return torch.where(v<n,v,2*n-1-v)
        out=F.conv2d(x[None,None][:,:,:,indices(x.shape[1])],weights.reshape(1,1,1,-1))
        return F.conv2d(out[:,:,indices(x.shape[0]),:],weights.reshape(1,1,-1,1))[0,0]

    def value_noise(self,h,w,grid):
        x=self.rand((max(2,h//grid),max(2,w//grid))).double()
        return F.interpolate(x[None,None],size=(h,w),mode='bilinear',align_corners=True)[0,0]

    def dirt(self,h,w,ratio):
        density=ratio*.8;x=.7*self.value_noise(h,w,20)+.3*self.value_noise(h,w,40)
        x=self.blur(x,4);x=(x-x.min())/(x.max()-x.min()+1e-8);threshold=1-density*.5
        stains=((x-threshold)/(1-threshold+1e-8)).clamp(0,1).pow(.8)
        y=torch.arange(h,device='cuda')[:,None];xx=torch.arange(w,device='cuda')[None,:]
        n=max(10,min(int(h*w*ratio*.4*.001),400));cy=self.integer(0,h,(n,));cx=self.integer(0,w,(n,));r=self.integer(2,6,(n,))
        intensity=self.rand((n,))*.5+.5;dust=torch.zeros((h,w),device='cuda')
        for i in range(n):dust+=torch.exp(-((y-cy[i]).square()+(xx-cx[i]).square())/(2*r[i].square()))*intensity[i]
        dust=self.blur(dust.clamp(0,1),1)
        smudge=torch.zeros((h,w),device='cuda')
        for _ in range(max(1,min(int(ratio*.25*4),8))):
            cy=self.integer(h//4,3*h//4);cx=self.integer(w//4,3*w//4);sx=self.integer(30,70);sy=self.integer(30,70)
            smudge+=torch.exp(-.5*(((y-cy)/sy).square()+((xx-cx)/sx).square()))*(self.rand()*.4+.5)
        smudge=self.blur(smudge.clamp(0,1),5)
        return torch.maximum(torch.maximum(stains,dust),smudge)

    def apply(self,images,configuration):
        noise=configuration['noise'];kind=self.choose(noise['types']);sample=dict(type=kind)
        if kind=='gaussian':sample['std']=self.choose(noise['gaussian']['std_range'])
        elif kind=='uniform':sample.update(low=noise['uniform']['low'],high=noise['uniform']['high'])
        elif kind=='salt_pepper':sample.update(amount=self.choose(noise['salt_pepper']['amount_range']),pepper_fraction=noise['salt_pepper']['salt_vs_pepper'])
        else:sample['scale']=self.choose(noise['exponential']['scale_range'])
        drop_prob=self.choose(configuration['drop_frame']['drop_prob_range']);ratio=self.choose(configuration['occlusion']['ratio_range'])
        drop={name:bool(self.rand()<drop_prob) for name in images};kept=None
        if all(drop.values()):kept=self.choose(list(images));drop[kept]=False
        out={};details={}
        for name,image in images.items():
            _,h,w=image.shape;x=image.float()/255;occluded=False
            if drop[name]:out[name]=torch.zeros_like(image);details[name]=dict(dropped=True,occluded=False);continue
            if bool(self.rand()<configuration['occlusion'].get('prob',1.)):
                x=x*(1-self.dirt(h,w,ratio)[None]*.55);occluded=True
            if kind=='gaussian':x=x+torch.randn(x.shape,device='cuda',generator=self.rng)*sample['std']
            elif kind=='uniform':x=x+self.rand(x.shape)*(sample['high']-sample['low'])+sample['low']
            elif kind=='exponential':x=x-self.rand(x.shape).clamp_min(torch.finfo(torch.float32).tiny).log()*sample['scale']
            else:
                count=int(h*w*sample['amount']);ys=self.integer(0,h,(count,));xs=self.integer(0,w,(count,));values=(self.rand((count,))>sample['pepper_fraction']).to(x.dtype)
                last=torch.full((h*w,),-1,device='cuda',dtype=torch.int64);last.scatter_reduce_(0,ys*w+xs,torch.arange(count,device='cuda'),reduce='amax',include_self=True)
                present=last>=0;flat=x.reshape(3,-1);flat[:,present]=values[last[present]]
            out[name]=(x*255).clamp(0,255).to(torch.uint8)
            details[name]=dict(dropped=False,occluded=occluded)
        self.events=dict(camera_noise=sample,drop_prob=drop_prob,occlusion_ratio=ratio,all_drop_prevention_kept_camera=kept,
            per_camera=details,operation_order='drop decisions; preserve one camera; dirt; noise; uint8 truncation',RNG='CUDA torch.Generator')
        return out,self.events
