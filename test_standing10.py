import math,sys,json,torch
from pathlib import Path
from supermimic.scripts.train import TrainConfig,setup_device,create_env
from supermimic.runners.supermimic_runner import build_world_model,build_actor
from supermimic.force import Guidance,observe
from mjlab.utils.lab_api.math import matrix_from_quat
device=setup_device('cuda:0')
task='SuperMimic-GenCoord-G1'
cfg=TrainConfig.from_task(task)
cfg.runner.force_guided=True
cfg.env.seed=11
mc=cfg.env.commands['motion']
mc.motion_file=str(Path('motions/force_val').resolve())
mc.pose_range={};mc.velocity_range={};mc.joint_position_range=(0.,0.)
mc.sampling_mode='uniform'
cfg.env.terminations={k:v for k,v in cfg.env.terminations.items() if k=='time_out'}
cfg.env.episode_length_s=30.
rows=[]
def add(kind,ids,targets,vec):
 for level,x in enumerate(targets):
  for _ in range(5):rows.append((kind,ids,level,x,vec))
for v in [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]]:
 for hand in [1,2]:add('hand',[hand],[.15,.25,.4],v)
 if not v[-1]:add('base',[0],[.25,.5,.75],v)
add('crouch',[1,2],[.08,.15,.23],[0,0,-1])
add('bend',[3,0],[15,30,45],[0,1,0])
for sign in [1,-1]:add('yaw',[4,5],[20,40,60],[0,0,sign])
add('rest',[0],[0],[0,0,0])
n=len(rows)
env=create_env(cfg.env,n,device);u=env.unwrapped
c=u.command_manager.get_term('motion');robot=c.robot
wm=build_world_model(cfg.runner,env,device)
g=Guidance(u)
a=build_actor(cfg.runner,wm,device)
p=Path(sys.argv[1])
a.load_state_dict(torch.load(p,map_location=device,weights_only=True));a.eval()
def stand(ids):
 c.set_time_steps(ids,torch.zeros(len(ids),device=device,dtype=torch.long))
 root=robot.data.default_root_state[ids].clone();root[:,:3]+=u.scene.env_origins[ids]
 robot.write_root_state_to_sim(root,env_ids=ids)
 robot.write_joint_state_to_sim(robot.data.default_joint_pos[ids],torch.zeros_like(robot.data.default_joint_pos[ids]),env_ids=ids)
 robot.reset(env_ids=ids)
c._resample_command=stand
c._update_command=lambda *args,**kwargs:None
obs,_=env.reset()
mask=torch.zeros(n,10,1,device=device);trans=torch.zeros(n,10,3,device=device);rot=trans.clone()
for i,(kind,ids,l,x,v) in enumerate(rows):
 if kind=='rest':continue
 mask[i,ids]=1.
 if kind in ['yaw','bend']:rot[i,ids if kind=='yaw' else [3]]=math.radians(x)*torch.tensor(v,device=device)
 else:trans[i,ids]=x*torch.tensor(v,device=device)
rep=wm.representation;trace=[]
g.cost=lambda: torch.zeros(n,device=device)
def spring(i):
 t=(step+i/4)/50
 gain=(1-math.cos(math.pi*max(0,min(t-2,8-t,1))))/2
 f=(target-g.actual())*120*mask
 g.seq[i].copy_(gain*f*(30/f.norm(dim=-1,keepdim=True).clamp_min(30)))
 Guidance.apply(g,i)
g.apply=spring
g.seq=torch.zeros(4,n,10,3,device=device)
with torch.inference_mode():
 for step in range(500):
  r=robot.data.root_link_pos_w.clone()
  pos=g.actual()
  R=matrix_from_quat(robot.data.root_link_quat_w)
  torso=matrix_from_quat(robot.data.body_link_quat_w[:,g.ids[3]])
  yaw=torch.atan2(R[:,1,0],R[:,0,0])
  pitch=torch.asin(-torso[:,2,0].clamp(-1,1))
  if step==0:target=pos.clone()
  if step==100:
   head=yaw
   h=torch.zeros(n,3,device=device);h[:,2]=head
   def matrix(v):
    t=v.norm(dim=-1,keepdim=True)
    return matrix_from_quat(torch.cat([torch.cos(t/2),.5*torch.sinc(t/(2*math.pi))*v],-1))
   H=matrix(h)[:,None]
   target=r[:,None]+(H@matrix(rot)@H.transpose(-2,-1)@(pos-r[:,None])[...,None]).squeeze(-1)+(H@trans[...,None]).squeeze(-1)
  trace.append(torch.cat([r,yaw[:,None],pitch[:,None],(pos-target).norm(dim=-1),pos[:,:,2]],1))
  state=obs['full_state']
  sensor=rep.compute_actor_sensor(rep.represent(state),obs['actor'],noisy=False)
  action=a.from_force(sensor[:,None],observe(g.hist))
  obs,_,done,_=env.step(action)
  assert not done.any()
  g.finish(done.bool())
torch.save((rows,torch.stack(trace).cpu()),p.parent/'stand.pt')
env.close()
