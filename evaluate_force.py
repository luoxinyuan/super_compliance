"""Run one deterministic episode per pilot validation clip with the official actor."""
import sys,json,os
from supermimic.force import Guidance,observe,penalty
from pathlib import Path
import torch
from supermimic.scripts.train import TrainConfig,setup_device,create_env
from supermimic.runners.supermimic_runner import build_world_model,build_actor
from supermimic.tasks.task_spec import build_actor_obs_td

def main():
    task='SuperMimic-GenCoord-G1'
    device=setup_device('cuda:0')
    mode=os.getenv("MODE","force")
    assert mode in ("force","gt","zero","blind","estimated")
    seed=int(os.getenv("SEED",11))
    torch.manual_seed(seed)
    cfg=TrainConfig.from_task(task)
    cfg.env.seed=seed
    cfg.runner.force_guided=mode!='gt'
    if cfg.runner.force_guided:
        weights=torch.load(sys.argv[1],map_location='cpu',weights_only=True)
        obs_dim=weights['obs_normalizer._mean'].shape[-1]
        width=weights['force_encoder.0.weight'].shape[1]-180
        assert (obs_dim,width) in ((97,97),(93,930))
        cfg.runner.actor_obs='proprio' if obs_dim==93 else 'rep_state'
        cfg.runner.history_length=width//obs_dim
        del weights
    mc=cfg.env.commands['motion']
    mc.motion_file=str(Path('motions/force_val').resolve())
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
    driver=Guidance(env.unwrapped) if cfg.runner.force_guided else None
    actor=build_actor(cfg.runner,wm,device)
    rep=wm.representation
    for path in sys.argv[1:]:
        actor.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        actor.eval()
        if driver:
            driver.hist.zero_()
            driver.prev.zero_()
        if mode=="estimated":
            from ts93 import estimator, estimated_history, tokens
            net=estimator().to(device).eval()
            net.load_state_dict(torch.load(os.environ["ESTIMATOR"],map_location=device,weights_only=True))
            memory=torch.zeros_like(driver.hist)
            est_stats=torch.zeros(4,device=device)
        trace=[]
        obs,_=env.reset()
        assert torch.equal(c.time_steps,starts+1)
        running=torch.ones(n,dtype=torch.bool,device=device)
        complete=running.clone().fill_(False)
        metrics=torch.zeros(n,3,device=device)
        with torch.inference_mode():
            for t in range(int((ends-starts).max())-1):
                state=obs['full_state']
                aux=rep.extract_aux_state(state)
                sensor=rep.compute_actor_sensor(rep.represent(state),obs['actor'],noisy=False)
                if t==0:
                    history=sensor.unsqueeze(1).repeat(1,cfg.runner.history_length,1)
                    print("Actor history",tuple(history.shape),flush=True)
                else:
                    shifted=torch.cat([history[:,1:],sensor.unsqueeze(1)],1)
                    history=torch.where(done.bool().view(-1,1,1),sensor.unsqueeze(1),shifted)
                frame=c.time_steps.clone()
                if driver:
                    hist=observe(driver.hist)
                    # The policy only sees state and past forces. No reference argument.
                    prompt=hist if mode=="force" else torch.zeros_like(hist)
                    if mode=="estimated":
                        reset=torch.ones_like(running) if t==0 else done.bool().flatten()
                        h=actor.obs_normalizer(history).flatten(1)
                        pred,memory=estimated_history(net,h,memory,reset)
                        prompt=tokens(memory)
                        gt_force=driver.hist[:,0].reshape(n,10,3)
                        force_hat=pred.reshape(n,10,3)*10
                        active=gt_force.norm(dim=-1)>1.
                        ok=(running & ~reset)[:,None]
                        on,off=ok & active,ok & ~active
                        est_stats+=torch.stack([((gt_force-force_hat).norm(dim=-1)*on).sum(),on.sum(),
                                                (force_hat.norm(dim=-1)*off).sum(),off.sum()])
                    a=actor.from_force(history,prompt)
                    fields=driver.begin(rep,aux,rep.represent(state),frame)
                    if mode=="zero":
                        driver.seq.zero_()
                    if t==5:
                        actor.alpha.fill_(1.)
                        _,goal=rep.compute_wm_goal(c.motion,frame,aux)
                        td=build_actor_obs_td({'motion':goal.roll(1,0)},history)
                        td["forces"]=prompt
                        torch.testing.assert_close(actor(td),actor.from_force(history,prompt))
                        print("reference independence passed",flush=True)
                else:
                    _,goal=rep.compute_wm_goal(c.motion,frame,aux)
                    a=actor(build_actor_obs_td({'motion':goal},history))
                obs,_,done,_=env.step(a)
                if driver:
                    load=driver.seq[-1].norm(dim=-1)
                    if t==5:
                        wrench=driver.robot.data.data.xfrc_applied[:,driver.robot.indexing.body_ids[driver.ids],:3]
                        torch.testing.assert_close(wrench[~done.bool()],driver.seq[-1,~done.bool()])
                        if mode!="zero": assert wrench.norm()>0
                        print('external wrench check',float(wrench.norm()),flush=True)
                    driver.finish(done.bool())
                term=env.unwrapped.termination_manager.terminated
                valid=running & ~done.bool()
                q=(c.robot_joint_pos-c.motion.joint_pos[frame]).abs().mean(-1)
                xy=(c.robot_anchor_pos_w-env.unwrapped.scene.env_origins-c.motion.root_pos_w[frame])[:,:2].norm(dim=-1)
                metrics[valid]+=torch.stack((q,xy,torch.ones_like(q)),1)[valid]
                trace.append(torch.stack((valid.float(),q,xy,load.sum(1) if driver else q*0),-1))
                complete|=running & (frame==ends-1) & ~term
                running=valid & (frame<ends-1)
        assert not running.any()
        good=metrics[:,2]>0
        errors=(metrics[good,:2]/metrics[good,2:]).mean(0)
        result=dict(actor=path,clips=n,completed=int(complete.sum()),valid_clips=int(good.sum()),mean_valid_steps=float(metrics[:,2].mean()),joint_rad=float(errors[0]),xy_m=float(errors[1]))
        trace=torch.stack(trace)
        result.update(mode=mode,seed=seed,groups={})
        labels=json.loads(Path('motions/force_val/sources.json').read_text())
        for k in sorted({x["category"] for x in labels}):
            subset=torch.tensor([x["category"]==k for x in labels],device=device)
            m=metrics[subset & good]
            result['groups'][k]=dict(completed=int(complete[subset].sum()),joint=float((m[:,0]/m[:,2]).mean()),xy=float((m[:,1]/m[:,2]).mean()))
        if driver:
            result['mean_total_N']=float(trace[:,:,3][trace[:,:,0].bool()].mean())
        if mode=="estimated":
            result.update(active_error_N=float(est_stats[0]/est_stats[1].clamp_min(1)),
                          inactive_prediction_N=float(est_stats[2]/est_stats[3].clamp_min(1)))
        print('EVAL' ,result,flush=True)
        Path(path).with_suffix(f'.flat_{mode}_{seed}.json').write_text(json.dumps(result,indent=2))
    env.close()
if __name__=='__main__':main()
