"""10KP prompts. The actor observes only completed intervals in the pelvis frame."""
import json
from pathlib import Path
import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

def schedule(progress):
  x = min(1., max(0., (progress - .1) / (8/15 - .1)))
  return x*x*(3-2*x)

def regulate(previous, cached, anchor, velocity, point, point_velocity):
  mask = cached.norm(dim=-1) > 1e-6
  target = 3*cached + mask[...,None]*(80*(anchor-point)+4*(velocity-point_velocity))
  n = target.norm(dim=-1)
  target = target*torch.minimum(30/n.amax(-1).clamp_min(30),60/n.sum(-1).clamp_min(60))[:,None,None]
  active = previous.norm(dim=-1)>0
  wait = (active | (target.norm(dim=-1)>0)).sum(-1,keepdim=True)>3
  target = target.masked_fill((wait & ~active)[...,None],0.)
  # 150 N/s, four 5 ms substeps. Same shared fraction for every point.
  delta = target-previous
  distance = delta.norm(dim=-1).amax(-1).clamp_min(.75)
  seq = torch.stack([previous+delta*(d/distance).clamp_max(1.)[:,None,None] for d in (.75,1.5,2.25,3.)])
  return seq,mask

def penalty(pos,anchor,mask):
  e = (pos-anchor).norm(dim=-1)*10.
  loss = torch.where(e<1,.5*e.square(),e-.5).clamp_max(2)
  return .75*(loss*mask).sum(1)/mask.sum(1).clamp_min(1)

def observe(hist):
  return hist[:,(0,1,2,4,8,16)].flatten(1)/10.

def advance(hist,rot,end):
  return torch.cat(((end@rot).flatten(1)[:,None],hist[:,:-1]),1)

class Guidance:
  def __init__(self,env):
    self.env=env
    cmd=env.command_manager.get_term("motion")
    self.cmd=cmd
    self.robot=cmd.robot
    assert env.cfg.decimation==4 and abs(env.step_dt-.02)<1e-6
    root=Path(cmd.cfg.motion_file)
    points=json.loads((root/'points.json').read_text())
    names=[]; offsets=[]
    for p in points:
      name=p['body']; off=p['offset']
      if name.endswith('hand_mimic'):
        off=[.11599999666, .000016093254*(1 if name.startswith('left') else -1),.00000461191]
        name=name.replace('hand_mimic','wrist_yaw_link')
      names.append(name); offsets.append(off)
    assert len(set(names))==10
    self.ids=[self.robot.body_names.index(n) for n in names]
    self.idx=torch.tensor([cmd.cfg.body_names.index(n) for n in names],device=env.device)
    self.local=torch.tensor(offsets,device=env.device,dtype=torch.float32)
    f=np.load(root/'forces.npy',mmap_mode='c')
    assert f.shape==(cmd.motion.time_step_total,10,3)
    self.cache=torch.from_numpy(f).to(env.device)
    self.hist=torch.zeros(env.num_envs,17,30,device=env.device)
    self.prev=torch.zeros(env.num_envs,10,3,device=env.device)
    env.force_driver=self

  def reference(self,ref):
    return ref[0][:,self.idx]+(matrix_from_quat(ref[1][:,self.idx])@self.local[...,None]).squeeze(-1)

  def query(self,frame,old_anchor,ref,bodies,previous):
    p,R,v,w=bodies
    offset=(R[:,self.idx]@self.local[...,None]).squeeze(-1)
    pos=p[:,self.idx]+offset
    vel=v[:,self.idx]+torch.cross(w[:,self.idx],offset,dim=-1)
    anchor=self.reference(ref)
    seq,mask=regulate(previous,self.cache[frame].float(),anchor,(anchor-old_anchor)*50,pos,vel)
    context=(seq.mean(0)@R[:,0]).flatten(1)/10.
    return seq,mask,anchor,context

  def position(self,bodies):
    return bodies[0][:,self.idx]+(bodies[1][:,self.idx]@self.local[...,None]).squeeze(-1)

  def actual(self):
    d=self.robot.data
    return d.body_link_pos_w[:,self.ids]+(matrix_from_quat(d.body_link_quat_w[:,self.ids])@self.local[...,None]).squeeze(-1)

  def begin(self,rep,aux,state,frame):
    # MJLab advances the command before acting. Row t is the force for t-1 -> t.
    c=self.cmd
    anchor0=self.reference(c._body_state((frame-1).clamp_min(0)))
    bodies=rep.world_frame_bodies(aux,state)
    self.seq,self.mask,self.anchor,context=self.query(frame,anchor0,(c._body_pos_w,c._body_quat_w),bodies,self.prev)
    return dict(force_context=context,force_history=self.hist.flatten(1).half(),
                previous_force=self.prev.flatten(1),prev_anchor=anchor0.flatten(1))

  def apply(self,i):
    arm=self.actual()-self.robot.data.body_com_pos_w[:,self.ids]
    self.robot.write_external_wrench_to_sim(self.seq[i],torch.cross(arm,self.seq[i],dim=-1),body_ids=self.ids)

  def cost(self):
    return penalty(self.actual()-self.env.scene.env_origins[:,None],self.anchor,self.mask)

  def finish(self,done):
    self.prev=self.seq[-1]
    self.hist=advance(self.hist,matrix_from_quat(self.robot.data.root_link_quat_w),self.prev)
    self.hist=self.hist.masked_fill(done[:,None,None],0.)
    self.prev=self.prev.masked_fill(done[:,None,None],0.)
