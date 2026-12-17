from ts93 import StudentMixin,estimated_history,balanced,optimize,save
import torch,torch.distributed as dist
from pathlib import Path
class FineTune(StudentMixin):
    def restore(self,source):
        self.setup_student(0)
        for group in self.est_opt.param_groups:group['lr']=3e-5
        def load(path):return torch.load(path,map_location=self.device,weights_only=True)
        folder,=source.glob('logs/*/*')
        actor=self.policy_learner.actor
        actor.load_state_dict(load(source/'student.pt'))
        assert actor.alpha.item()==1.
        self.est.load_state_dict(load(source/'estimator.pt'))
        self._wm.load_bundle(load(folder/'world_model.pt'))
        self.policy_learner.critic.load_state_dict(load(folder/'critic.pt'))
        self.networks.update(estimator=self.est,decoder=actor.decoder,force_encoder=actor.force_encoder)
        self.wm_env.ft_norm=actor.obs_normalizer
        self.wm_env.ft_est=self.est
        self.predicted_N=torch.zeros_like(self.driver.hist)
        print('RESTORED',source,'estimated force only, sim + WM',self.cfg.policy,flush=True)
    def _update_actor_normalization(self,actor_inputs):
        # Keep the input normalization shared with the distilled estimator fixed.
        pass
    def step(self):
        with torch.no_grad():
            h=self.policy_learner.actor.obs_normalizer(self._sim_history).flatten(1)
            gt=self.driver.hist[:,0]/10.
        pred,mem=estimated_history(self.est,h,self.predicted_N/10.,~self.valid)
        self.predicted_N=mem*10.
        loss=balanced(pred,gt,self.valid)
        optimize(self.est_opt,loss)
        if self.index%50==0:
            self.log_ts({'FT/balanced':loss.detach(),'FT/pred_N':self.predicted_N[:,0].reshape(-1,3).norm(dim=-1).mean()},self.index)
        n=super(StudentMixin,self).step()
        self.valid=self.next_valid
        return n
    def snapshot(self,step):
        folder=Path(f'step_{step:05d}')
        folder.mkdir(exist_ok=True)
        for name,net in [('student',self.policy_learner.actor),('estimator',self.est)]:
            save(str(folder/name)+'.pt',net)
            save(name+'.pt',net)
