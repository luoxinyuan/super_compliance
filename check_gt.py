"""Run one deterministic episode per pilot validation clip with the official actor."""
import sys,json
from pathlib import Path
import torch
from supermimic.scripts.train import TrainConfig,setup_device,create_env
from supermimic.runners.supermimic_runner import build_world_model,build_actor
from supermimic.tasks.task_spec import build_actor_obs_td

def main():
    task='SuperMimic-GenCoord-G1'
    device=setup_device('cuda:0')
    seed=int(sys.argv[1]);torch.manual_seed(seed)
    cfg=TrainConfig.from_task(task)
    cfg.env.seed=seed
    mc=cfg.env.commands['motion']
    mc.motion_file=str(Path('motions/val').resolve())
    mc.pose_range={};mc.velocity_range={};mc.joint_position_range=(0.,0.)
    mc.sampling_mode='uniform'
    n=64
    env=create_env(cfg.env,n,device)
    c=env.unwrapped.command_manager.get_term('motion')
    ends=c.motion.motion_ends
    assert len(ends)==n
    starts=torch.cat((ends.new_zeros(1),ends[:-1]))
    def fixed(ids):
        c.time_steps[ids]=starts[ids]
    c._uniform_sampling=fixed
    wm=build_world_model(cfg.runner,env,device)
    actor=build_actor(cfg.runner,wm,device)
    rep=wm.representation
    for path in sys.argv[2:]:
        actor.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        actor.eval()
        permute=bool(int(__import__("os").getenv("SHUFFLE","0")))
        trace=[]
        obs,_=env.reset()
        initial=obs["full_state"].clone()
        assert torch.equal(c.time_steps,starts+1)
        running=torch.ones(n,dtype=torch.bool,device=device)
        complete=running.clone().fill_(False)
        metrics=torch.zeros(n,3,device=device)
        with torch.inference_mode():
            for t in range(int((ends-starts).max())-1):
                state=obs['full_state']
                aux=rep.extract_aux_state(state)
                sensor=rep.compute_actor_sensor(rep.represent(state),obs['actor'],noisy=False)
                frame=c.time_steps.clone()
                idx=torch.minimum(starts+1+t,ends-1).roll(1) if permute else frame
                _,goal=rep.compute_wm_goal(c.motion,idx,aux)
                a=actor(build_actor_obs_td({'motion':goal},sensor[:,None]))
                obs,_,done,_=env.step(a)
                term=env.unwrapped.termination_manager.terminated
                valid=running & ~done.bool()
                q=(c.robot_joint_pos-c.motion.joint_pos[frame]).abs().mean(-1)
                xy=(c.robot_anchor_pos_w-env.unwrapped.scene.env_origins-c.motion.root_pos_w[frame])[:,:2].norm(dim=-1)
                metrics[valid]+=torch.stack((q,xy,torch.ones_like(q)),1)[valid]
                tm=env.unwrapped.termination_manager
                trace.append(torch.stack([valid.float(),q,xy,running & tm.get_term("anchor_pos"),running & tm.get_term("anchor_ori")],1))
                complete|=running & (frame==ends-1) & ~term
                running=valid & (frame<ends-1)
        assert not running.any()
        good=metrics[:,2]>0
        errors=(metrics[good,:2]/metrics[good,2:]).mean(0)
        result=dict(actor=path,clips=n,completed=int(complete.sum()),valid_clips=int(good.sum()),mean_valid_steps=float(metrics[:,2].mean()),joint_rad=float(errors[0]),xy_m=float(errors[1]))
        print('EVAL',result,flush=True)
        torch.save(dict(trace=torch.stack(trace).cpu(),complete=complete.cpu(),initial=initial.cpu(),result=result),f'snapshots/check_{seed}_{int(permute)}.pt')
    env.close()
if __name__=='__main__':main()
