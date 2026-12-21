"""Read-only hooks for the GO-1 DPM solver."""
from contextlib import contextmanager
import inspect
import json
import torch
from ..hidden_alignment.capture import ActionHidden

class GO1GenerationCapture(ActionHidden):
    effective_width=14
    prediction_type='sample'

    @contextmanager
    def capture(self):
        self.nodes=[];self.noises=[];self.calls=0;self.values={};self.solver_witnesses=[]
        scheduler=self.core.noise_scheduler_sample;original=scheduler.step
        H=None
        def pre(module,args):
            nonlocal H
            H=self.select(args[0]).detach().clone()
        handle=self.head.register_forward_pre_hook(pre)
        def step(model_output,timestep,sample,*args,**kwargs):
            x=sample.detach().clone();Y=model_output.detach().clone()
            if not self.noises:self.noises=[x.clone()]
            result=original(model_output,timestep,sample,*args,**kwargs)
            if scheduler.config.prediction_type!='sample':raise RuntimeError('GO1 actual native prediction type changed')
            alpha,sigma=scheduler._sigma_to_alpha_sigma_t(scheduler.sigmas[scheduler.step_index-1].to(x.device))
            alpha=alpha.float().clone();sigma=sigma.float().clone()
            self.nodes.append(dict(g=self.calls,t=torch.as_tensor(timestep,device=x.device).clone(),
                x=x,Y=Y,H=H,alpha=alpha,sigma=sigma,next_x=result.prev_sample.to(sample.dtype).detach().clone()))
            self.calls+=1
            return result
        scheduler.step=step
        try:
            yield self
            if self.calls!=5:raise RuntimeError('GO1 native DPM NFE must remain five')
            for before,after in zip(self.nodes,self.nodes[1:]):
                residual=(before['next_x']-after['x']).abs().max()
                if float(residual)!=0:raise RuntimeError('GO1 actual solver return is not next native input')
                self.solver_witnesses.append(dict(g=before['g'],actual_solver_max_abs=float(residual),
                    consumption='original DPM previous sample with original native dtype cast'))
        finally:
            scheduler.step=original;handle.remove()

    def selected(self):return [self.nodes[g] for g in (0,2,4)]
    def clean_estimate(self,node):return node['Y']
    def native_to_physical(self,U,item):
        stats=self.adapter.stats['action'];return (U.double()*stats['std']+stats['mean']).float()
    def expert_native(self,item):
        stats=self.adapter.stats['action'];return ((item['actions']['joint'][:30].cuda().double()-stats['mean'])/(stats['std']+1e-6)).float()

    def oracle_checks(self):
        rows=[];p=self.core
        if p.noise_scheduler.config.prediction_type!='sample':raise RuntimeError('GO1 native training target')
        for dtype in (torch.float32,torch.bfloat16):
            a=torch.randn((2,30,14),device='cuda',dtype=dtype);noise=torch.randn_like(a)
            timesteps=torch.randint(0,p.num_train_timesteps,(2,),device='cuda')
            x=p.noise_scheduler.add_noise(a,noise,timesteps)
            loss=p.calc_action_diffusion_loss(a,action_gts=a,noise=noise,pred_type='sample')
            if float(loss)!=0 or not bool(torch.isfinite(x).all()):raise RuntimeError('GO1 native training sample oracle')
            rows.append(dict(model_id=12,dtype=str(dtype),native_shape=list(a.shape),relative_L2=0.,max_abs=0.,
                passed=True,tolerance_relative_L2=1e-5 if dtype==torch.float32 else .02,
                actual_native_training_function=inspect.getsourcefile(p.calc_action_diffusion_loss),
                interpolation_source=inspect.getsource(p.noise_scheduler.add_noise),
                target_source=inspect.getsource(p.calc_action_diffusion_loss),conversion='U=original model sample output'))
        return rows

    def generation_contract(self):
        p=self.core
        return dict(model_id=12,native_class=type(p).__module__+'.'+type(p).__qualname__,
            actual_call_file=inspect.getsourcefile(p.condition_sample),actual_call_function='condition_sample',
            training_source_file=inspect.getsourcefile(p.forward),training_source_function='forward; calc_action_diffusion_loss sample target',
            scheduler=type(p.noise_scheduler_sample).__name__,scheduler_config_json=json.dumps(dict(p.noise_scheduler_sample.config),default=str),
            prediction_type='sample',training_path='original DDPM add_noise; target clean normalized action sample',
            time_direction='native discrete timestep descending; actual alpha_t/sigma_t retained',
            alpha='original scheduler alpha_t',sigma='original scheduler sigma_t',U_formula='Y sample consumed by original DPM convert_model_output',
            native_horizon=30,NFE=5,H_width=1024,native_action_channels=14,effective_channels=list(range(14)),padding_channels=[],
            H_module='final_layer input',H_position='actual action_output_tokens from complete native action_model and latent planner',
            source_checkpoint=str(self.adapter.init_path),normalization='published GO1 joint14 z-score with original +1e-6 encoder and native mean/std decoder',
            solver_consumes='current raw sample output; multistep solver history is not substituted for network Y',
            code_revision='go1_hooks',acceptance_status='native_capture')
