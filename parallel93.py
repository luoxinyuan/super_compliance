"""torchrun launcher for independent simulation and synchronized model updates."""
import os,sys
rank=int(os.environ['RANK'])
local=int(os.environ['LOCAL_RANK'])
gpu=os.environ['CUDA_VISIBLE_DEVICES'].split(',')[local]
os.environ['CUDA_VISIBLE_DEVICES']=gpu
if rank:os.environ['WANDB_MODE']='disabled'
from pathlib import Path
import time,datetime,hashlib,json
import torch,torch.distributed as dist
from supermimic.scripts.train import TrainConfig,setup_device,create_env
from supermimic.runners.supermimic_runner import SuperMimicRunner
root=Path(__file__).resolve().parent
task='SuperMimic-GenCoord-G1'
steps=int(sys.argv[1])
student_steps=int(sys.argv[2]) if len(sys.argv)>2 else 0
if student_steps:
    from ts93 import StudentMixin
    assert student_steps>=60 and steps>40
else:
    class StudentMixin: pass
device=setup_device('cuda:0')
torch.cuda.set_device(0)
dist.init_process_group('nccl',device_id=torch.device(device),timeout=datetime.timedelta(minutes=15))
world=dist.get_world_size()
cfg=TrainConfig.from_task(task)
cfg.env.seed=13200+rank
cfg.env.commands['motion'].motion_file=str(root/'motions/force_train')
r=cfg.runner
r.force_guided=True;r.actor_obs='proprio';r.history_length=10
r.max_iterations=steps+1;r.save_interval=steps
r.wandb_project='force-mimic-exp3';r.run_name=f'10kp-p93-parallel-test-{world}gpu-{steps}'
if student_steps:
    r.run_name=f'10kp-p93-TS-{world}gpu-{steps}-{student_steps}'
    r.save_interval=1000 if steps%1000==0 else steps
cfg.env.commands['motion'].sampling_mode='external' if r.sampling_mode=='return' else r.sampling_mode
print('rank',rank,'physical_gpu',gpu,'seed',cfg.env.seed,flush=True)
env=create_env(cfg.env,4096,device)
class Runner(StudentMixin,SuperMimicRunner):
    def _init_wandb(self,log_dir):
        if rank==0:super()._init_wandb(log_dir)
    def _create_log_dir(self):
        if rank:return Path.cwd()
        return super()._create_log_dir()
    def audit(self,step):
        # Bitwise compare parameters and running moments on both GPUs.
        result={}
        for name,module in self.networks.items():
            h=hashlib.sha256()
            for v in module.state_dict().values():
                assert torch.isfinite(v).all(),name
                h.update(v.detach().cpu().numpy().tobytes())
            result[name]=h.hexdigest()
        result['motions']=hashlib.sha256(self.motion_cmd.time_steps.cpu().numpy().tobytes()).hexdigest()
        rows=[None]*world;dist.all_gather_object(rows,result)
        for k in self.networks:
            assert all(row[k]==rows[0][k] for row in rows),(step,k,rows)
        assert len({x['motions'] for x in rows})==world
        if step>0:
            for k,net in self.networks.items():
                assert any(not torch.equal(p,p0) for p,p0 in zip(net.parameters(),self.initial[k])),k
        if not rank:
            print('SYNC_OK',step,rows,flush=True)
            Path(f'audit_{step}.json').write_text(json.dumps(rows,indent=2))
    def step(self):
        if self.index==40:
            dist.barrier();torch.cuda.synchronize();self.start=time.monotonic()
        n=super().step()
        self.index+=1
        return n
    def _cleanup(self):
        dist.barrier();torch.cuda.synchronize()
        seconds=time.monotonic()-self.start
        self.audit(steps)
        print('BENCH',rank,'seconds',seconds,'env_steps_per_sec',(steps+1-40)*world*4096/seconds,flush=True)
        if student_steps:
            release_graphs(self)
            self.distill()
        super()._cleanup()
def release_graphs(runner):
    # Release captured NCCL work before destroying its communicator.
    torch.cuda.synchronize()
    for learner in (runner.world_model_learner,runner.policy_learner):
        graph=learner._captured_update._graph
        if graph is not None:
            graph.reset()
            learner._captured_update._graph=None
    torch.cuda.synchronize()
    print("graphs released",rank,flush=True)
try:
    runner=Runner(env,r,task,device=device)
    runner.index=0
    runner.networks={'actor':runner.policy_learner.actor,'critic':runner.policy_learner.critic,'wm':runner._dynamics}
    if student_steps:
        runner.setup_student(student_steps)
        runner.networks["estimator"]=runner.est
    if rank:runner.logger.log=lambda **kw:runner.logger.ep_extras.clear()
    with torch.no_grad():
        for module in runner.networks.values():
            for v in module.state_dict().values():dist.broadcast(v,0)
        runner.initial={k:[v.detach().clone() for v in net.parameters()] for k,net in runner.networks.items()}
    runner.audit(0)
    runner.run()
    if not student_steps:release_graphs(runner)
    dist.barrier()
except BaseException:
    import traceback
    traceback.print_exc()
    if 'runner' in globals(): release_graphs(runner)
    raise
finally:
    dist.destroy_process_group()
    print("group released",rank,flush=True)
