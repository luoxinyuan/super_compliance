"""Build an isolated finetuning runner without modifying live pretraining jobs."""
from pathlib import Path
import shutil,sys
base=Path(__file__).resolve().parent
out=Path(sys.argv[1]).resolve()
pkg=out/'supermimic'
shutil.copytree(base/'supermimic/src/supermimic',pkg,ignore=shutil.ignore_patterns('__pycache__'))
def edit(path,pairs):
 s=path.read_text()
 for a,b in pairs:
  assert s.count(a)==1,a
  s=s.replace(a,b)
 path.write_text(s)
edit(pkg/'runners/supermimic_runner.py',[
 ('alpha=schedule(step/max(1,self.cfg.max_iterations-1))','alpha=1.0'),
 ('actor_td["forces"]=observe(self.driver.hist)','actor_td["forces"]=observe(self.predicted_N)'),
 ('extra_fields.update(self.driver.begin(self._representation,aux_state,rep_state,motion_times))','''extra_fields.update(self.driver.begin(self._representation,aux_state,rep_state,motion_times))
        # Only estimated force observations enter replay. Physical forces remain in dynamics context.
        extra_fields["force_history"]=self.predicted_N.flatten(1).half()'''),
 ('checkpoint_files = [world_model_path, actor_path]','''est_path=str(log_dir/"estimator.pt")
        torch.save(self.est.state_dict(),est_path)
        checkpoint_files = [world_model_path, actor_path,est_path]
        self.snapshot(step)''')])
edit(pkg/'envs/world_model_env.py',[
 ('self.fhist=advance(self.fhist,bodies[1][:,0],self.previous)',''),
 ('return self.get_observations(), rewards, term_prob','''# Simulated student sees only the sensor-based estimate, as in deployment.
    with torch.no_grad():
      sensor_window=torch.cat([self._past_sensors,self._latest_sensor[:,None]],1)
      h=self.ft_norm(sensor_window).flatten(1)
      predicted=self.ft_est(h)*10.
      self.fhist=torch.cat((predicted[:,None],self.fhist[:,:-1]),1)
    return self.get_observations(), rewards, term_prob''')])
edit(pkg/'models.py',[('      zm=self.encoders["motion"](self.goal_normalizers["motion"](obs_td["goal_motion"])).tanh()', '      zm=zf')])
shutil.copy(base/'parallel93.py',out/'train.py')
shutil.copy(base/'ts93.py',out/'ts93.py')
edit(out/'train.py',[
 ('root=Path(__file__).resolve().parent',f'root=Path({str(base)!r})'),
 ('class StudentMixin: pass','from finetune import FineTune as StudentMixin'),
 ("cfg.env.commands['motion'].sampling_mode=","r.policy.lr=2e-5;r.wm.lr=5e-5;r.save_interval=1000;r.run_name=f'10kp-p93-StudentRL-{world}gpu-{steps}'\ncfg.env.commands['motion'].sampling_mode="),
 ('    if rank:runner.logger','    runner.restore(root/"logs/ts93/full12k")\n    if rank:runner.logger'),
 ('        self.index+=1','        if self.index==100:self.audit(100)\n        self.index+=1')])
shutil.copy(base/'finetune.py',out/'finetune.py')
