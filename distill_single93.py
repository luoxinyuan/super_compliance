"""Train a fresh estimator under a frozen Teacher, then use the existing DAgger loop."""
import os,hashlib,json
from pathlib import Path
import torch,torch.distributed as dist
from supermimic.scripts.train import TrainConfig,setup_device,create_env
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.force import observe
from ts93 import StudentMixin,balanced,optimize,save

base=Path(os.environ['EXP3'])
teacher=Path(os.environ['TEACHER_DIR'])
warmup=12000
length=3000
device=setup_device('cuda:0')
torch.cuda.set_device(0)
dist.init_process_group('nccl',device_id=torch.device(device))
assert dist.get_world_size()==1
task='SuperMimic-GenCoord-G1'
cfg=TrainConfig.from_task(task)
cfg.env.seed=13200
cfg.env.commands['motion'].motion_file=str(base/'motions/force_train')
r=cfg.runner
r.force_guided=True
r.actor_obs='proprio'
r.history_length=10
r.max_iterations=warmup
r.wandb_project='force-mimic-exp3'
r.run_name=f'10kp-{teacher.name}-1gpu-est12k-distill3k'
cfg.env.commands['motion'].sampling_mode='external' if r.sampling_mode=='return' else r.sampling_mode

def digest(model):
    h=hashlib.sha256()
    for x in model.state_dict().values():
        assert torch.isfinite(x).all()
        h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()

class Single(StudentMixin,SuperMimicRunner):
    def audit(self,step):
        hashes={k:digest(v) for k,v in self.networks.items()}
        assert hashes['teacher']==self.orig['teacher']
        if step:
            assert hashes['estimator']!=self.orig['estimator']
            if 'student' in hashes: assert hashes['student']!=hashes['teacher']
        print('AUDIT_OK',step,hashes,flush=True)
        Path(f'audit_{step}.json').write_text(json.dumps(hashes,indent=2))

    def run(self):
        import wandb
        actor=self.policy_learner.actor.eval().requires_grad_(False)
        actor.load_state_dict(torch.load(teacher/'actor.pt',map_location=device,weights_only=True))
        assert actor.alpha.item()==1.
        self.setup_student(length)
        self.networks={'teacher':actor,'estimator':self.est}
        self.initial={}
        self.orig={k:digest(v) for k,v in self.networks.items()}
        self.audit(0)
        self._init_wandb(self._create_log_dir())
        wandb.config.update(dict(teacher_source=str(teacher),estimator_steps=warmup,distill_steps=length))
        self.env.reset()
        self._seed_sim_history()
        rep=self._representation
        g=self.driver
        for i in range(warmup):
            with torch.no_grad():
                h=actor.obs_normalizer(self._sim_history).flatten(1)
                target=g.hist[:,0]/10.
            loss=balanced(self.est(h),target,self.valid)
            optimize(self.est_opt,loss)
            if i%100==0 or i==warmup-1:
                self.log_ts({'Estimator/balanced':loss.detach(),'Estimator/valid':self.valid.float().mean()},i)
            if i==100 or i==warmup-1:self.audit(i+1)
            if (i+1)%1000==0:save('teacher_estimator.pt',self.est)
            with torch.inference_mode():
                state=self.env.get_observations()['full_state']
                action=actor.from_force(self._sim_history,observe(g.hist))
                g.begin(rep,rep.extract_aux_state(state),rep.represent(state),self.motion_cmd.time_steps.clone())
                nxt,_,done,_=self.env.step(action)
                g.finish(done.bool())
                self._advance_sim_history(nxt['actor'],done)
                self.valid=self.next_valid
        self.distill()
        self._cleanup()

try:
    env=create_env(cfg.env,4096,device)
    Single(env,r,task,device=device).run()
finally:
    dist.destroy_process_group()
