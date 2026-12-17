"""Proprio-only 10KP force inference, supervised on completed MJLab intervals."""
import copy, os
from pathlib import Path
import torch
import torch.distributed as dist
from supermimic.models import build_mlp
from supermimic.force import observe
from supermimic.sync_train import average_gradients

def estimator():
    return build_mlp(930,(512,256),30)

def balanced(pred,target,valid):
    # Both arrays are in units of 10 N. Global counts handle rare contacts.
    p,t=pred.reshape(-1,10,3),target.reshape(-1,10,3)
    on=t.norm(dim=-1)>.1
    masks=torch.stack([on,~on]) & valid.view(1,-1,1)
    counts=masks.sum(1).float()
    dist.all_reduce(counts)
    err=torch.stack([(p-t).square().mean(-1),p.square().mean(-1)])
    mse=(err*masks).sum(1)*dist.get_world_size()/counts.clamp_min(1)
    return (mse[0]+.1*mse[1]).mean()

def optimize(opt,loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    average_gradients([opt])
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],1.)
    opt.step()

def policy(actor,h,forces):
    z=actor.force_encoder(torch.cat((h,forces),1)).tanh()
    return actor.decoder(torch.cat((z,h),1)),z

def estimated_history(net,h,memory,reset):
    # Only proprio and the student's own past predictions enter this path.
    now=net(h)
    updated=torch.cat([now.detach()[:,None],memory[:,:-1]],1)
    return now,updated.masked_fill(reset.reshape(-1,1,1),0.)

def tokens(memory):
    return memory[:,(0,1,2,4,8,16)].flatten(1)

def save(name,module):
    if dist.get_rank()==0:
        torch.save(module.state_dict(),name+'.tmp')
        os.replace(name+'.tmp',name)

class StudentMixin:
    def setup_student(self,length):
        self.distill_steps=length
        self.est=estimator().to(self.device)
        self.est_opt=torch.optim.Adam(self.est.parameters(),lr=3e-4,fused=True)
        self.valid=torch.zeros(self.env.num_envs,dtype=torch.bool,device=self.device)

    def _advance_sim_history(self,next_actor,dones):
        self.next_valid=~dones.bool().reshape(-1)
        super()._advance_sim_history(next_actor,dones)

    def step(self):
        # Before env.step: the latest GT force is from the interval ending now.
        with torch.no_grad():
            h=self.policy_learner.actor.obs_normalizer(self._sim_history).flatten(1)
            target=self.driver.hist[:,0]/10.
        loss=balanced(self.est(h),target,self.valid)
        optimize(self.est_opt,loss)
        if self.index%50==0:
            self.log_ts({'Estimator/balanced':loss.detach()},self.index)
        if self.index%1000==0 or self.index==self.cfg.max_iterations-1:
            save('teacher_estimator.pt',self.est)
        count=super().step()
        self.valid=self.next_valid
        return count

    def log_ts(self,values,step):
        import wandb
        x=torch.stack(list(values.values())).detach()
        dist.all_reduce(x)
        x/=dist.get_world_size()
        assert torch.isfinite(x).all(),values.keys()
        if not dist.get_rank():
            record=dict(zip(values,x.tolist()))
            print('TS',step,record,flush=True)
            wandb.log(record,step=step//self.cfg.log_interval,commit=False)

    def distill(self):
        import wandb
        teach=self.policy_learner.actor.eval().requires_grad_(False)
        assert teach.alpha.item()==1.
        save('teacher.pt',teach)
        stu=copy.deepcopy(teach)
        opt=torch.optim.Adam([dict(params=stu.force_encoder.requires_grad_().parameters(),lr=1e-4),
                              dict(params=stu.decoder.requires_grad_().parameters(),lr=2e-5)],fused=True)
        self.networks['student']=stu
        self.initial['student']=[p.detach().clone() for p in stu.parameters()]
        for group in self.est_opt.param_groups:group['lr']=1e-4
        if not dist.get_rank():Path('status').write_text('distilling\n')
        g=self.driver
        memory=torch.zeros_like(g.hist)
        # Continue teacher episodes, warm up the estimator history before takeover.
        chosen=torch.zeros_like(self.valid)
        for i in range(self.distill_steps):
            with torch.no_grad():
                obs=self.env.get_observations()
                h=teach.obs_normalizer(self._sim_history).flatten(1)
                gt=observe(g.hist)
                target,z=policy(teach,h,gt)
            pred,memory=estimated_history(self.est,h,memory,~self.valid)
            loss_f=balanced(pred,gt[:,:30],self.valid)
            optimize(self.est_opt,loss_f)
            if i>=17:
                action,zs=policy(stu,h,tokens(memory))
                la=(action-target).square().mean()
                lz=(zs-z).square().mean()
                optimize(opt,la+.1*lz)
            else:
                action=target
                la=lz=target.new_zeros(())
            if i%25==0 or i==self.distill_steps-1:
                self.log_ts({'Distill/action':la,'Distill/latent':lz,'Distill/force':loss_f,
                             'Distill/student_fraction':chosen.float().mean()},self.cfg.max_iterations+10+i)
            with torch.inference_mode():
                frac=min(1.,max(0.,(i-17)/(.65*self.distill_steps)))
                if i%32==17 or frac==1:
                    chosen=torch.rand_like(chosen,dtype=torch.float32)<frac
                state=obs['full_state']
                rep=self._representation
                g.begin(rep,rep.extract_aux_state(state),rep.represent(state),self.motion_cmd.time_steps.clone())
                applied=torch.where(chosen[:,None],action.detach(),target)
                nxt,_,done,_=self.env.step(applied)
                g.finish(done.bool())
                self._advance_sim_history(nxt['actor'],done)
                self.valid=self.next_valid
                if (i+1)%500==0 or i==self.distill_steps-1:
                    save('student.pt',stu)
                    save('estimator.pt',self.est)
        self.audit(self.cfg.max_iterations+self.distill_steps)
        if not dist.get_rank():
            art=wandb.Artifact('student-'+wandb.run.id,type='model')
            for f in ('teacher.pt','teacher_estimator.pt','student.pt','estimator.pt'):art.add_file(f)
            wandb.log_artifact(art)
