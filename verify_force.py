"""Compare actual MuJoCo, replay and imagined forces at identical start states."""
import torch
from tensordict import TensorDict
from pathlib import Path
from supermimic.scripts.train import TrainConfig,setup_device,create_env
from supermimic.runners.supermimic_runner import build_world_model,build_actor
from supermimic.envs.world_model_env import WorldModelEnv
from supermimic.force import Guidance,observe
from supermimic.tasks.task_spec import build_actor_obs_td
from mjlab.utils.lab_api.math import matrix_from_quat

def main():
    device=setup_device('cuda:0')
    cfg=TrainConfig.from_task('SuperMimic-GenCoord-G1')
    cfg.env.seed=11
    cfg.runner.force_guided=True
    mc=cfg.env.commands['motion']
    mc.motion_file=str(Path('motions/force_val').resolve())
    mc.pose_range={};mc.velocity_range={};mc.joint_position_range=(0.,0.)
    mc.sampling_mode='uniform'
    env=create_env(cfg.env,64,device)
    wm=build_world_model(cfg.runner,env,device)
    driver=Guidance(env.unwrapped)
    actor=build_actor(cfg.runner,wm,device)
    actor.load_state_dict(torch.load('snapshots/force_initial.pt',weights_only=True,map_location=device))
    actor.eval()
    rep=wm.representation
    c=driver.cmd
    imagine=WorldModelEnv(wm.dynamics,rep,env,actor.task_specs[:1],1,.05,driver)
    obs,_=env.reset()
    state=obs['full_state']
    aux=rep.extract_aux_state(state)
    frame=c.time_steps.clone()
    s=rep.represent(state)
    batch=driver.begin(rep,aux,s,frame)
    actual=driver.actual()-env.unwrapped.scene.env_origins[:,None]
    point=driver.position(rep.world_frame_bodies(aux,s))
    print('max FK deviation m',float((actual-point).abs().max()))
    torch.testing.assert_close(actual,point,rtol=0,atol=.001)
    batch.update(state=state,prev_action=s.new_zeros((64,29)),motion_time=frame,sim_ctx=wm.sim_context.read(env.unwrapped))
    td=imagine.reset(TensorDict(batch,batch_size=[64]))
    _,_,_,ctx=driver.query(frame,imagine.old_anchor,imagine._ref_body_state,imagine.bodies,imagine.previous)
    torch.testing.assert_close(ctx,batch['force_context'],atol=5e-5,rtol=1e-4)
    assert ctx.norm()>0
    for k in range(4):
        driver.apply(k)
        applied=driver.robot.data.data.xfrc_applied[:,driver.robot.indexing.body_ids[driver.ids]]
        torch.testing.assert_close(applied[:,:,:3],driver.seq[k])
        arm=driver.actual()-driver.robot.data.body_com_pos_w[:,driver.ids]
        torch.testing.assert_close(applied[:,:,3:],torch.cross(arm,driver.seq[k],dim=-1))
    print('force context, substep force and torque passed',float(ctx.norm()))
    actor.alpha.fill_(1.)
    for _ in range(4):
        td,_,_=imagine.step(actor(td))
    a=actor(td)
    torch.testing.assert_close(a,actor.from_force(td['history'],td['forces']))
    b=td.clone();b['goal_motion']=b['goal_motion'].roll(1,0)
    torch.testing.assert_close(a,actor(b))
    a.square().mean().backward()
    assert all(p.grad is None or not p.grad.any() for p in actor.encoders.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in actor.force_encoder.parameters())
    assert actor.force_encoder[0].weight.grad[:,-180:].norm()>0
    print('force-only gradient and reference invariance passed')
    env.close()
if __name__=='__main__':main()
