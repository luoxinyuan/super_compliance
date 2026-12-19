"""CPU MuJoCo deployment for the 93x10 estimated-force Student checkpoints."""
from pathlib import Path
import re,json
import mujoco
import numpy as np
import torch
from supermimic.models import build_mlp
from supermimic.scripts.train import TrainConfig
from mjlab.scene import Scene
from rsl_rl.modules import EmpiricalNormalization

ROOT=Path(__file__).resolve().parents[1]
MODELS={'dual12':'ft6k','single12':'single_12k/ft','single60':'single_60k/ft'}
torch.set_num_threads(1)

class Student:
    def __init__(self,folder):
        def load(name):
            return torch.load(folder/name,map_location='cpu',weights_only=True)
        weights=load('student.pt')
        assert weights['alpha'].item()==1.
        self.norm=EmpiricalNormalization(93)
        width=weights['force_encoder.0.weight'].shape[1]
        assert width in (1110,1218)
        self.force_dim=(width-930)//6
        self.encoder=build_mlp(width,(512,512,256),32)
        self.decoder=build_mlp(962,(2048,1024,512,256),29)
        self.est=build_mlp(930,(512,256),self.force_dim)
        self.est.load_state_dict(load('estimator.pt'))
        for name,net in [('obs_normalizer',self.norm),('force_encoder',self.encoder),('decoder',self.decoder)]:
            net.load_state_dict({k[len(name)+1:]:v for k,v in weights.items() if k.startswith(name+'.')})
            net.eval()
        self.est.eval()
        self.reset()

    def reset(self):
        self.history=None
        self.memory=torch.zeros(17,self.force_dim)

    @torch.inference_mode()
    def act(self,sensor):
        row=torch.as_tensor(sensor,dtype=torch.float32).view(1,93)
        first=self.history is None
        self.history=row.repeat(10,1) if first else torch.cat((self.history[1:],row))
        h=self.norm(self.history).view(1,-1)
        if not first:
            self.memory=torch.cat((self.est(h),self.memory[:-1]))
        prompt=self.memory[[0,1,2,4,8,16]].reshape(1,-1)
        z=self.encoder(torch.cat((h,prompt),1)).tanh()
        return self.decoder(torch.cat((z,h),1))[0].numpy(),self.memory[0].reshape(-1,3).numpy()*10

class Simulation:
    def __init__(self,policy):
        cfg=TrainConfig.from_task('SuperMimic-GenCoord-G1').env
        cfg.scene.num_envs=1
        self.model=m=Scene(cfg.scene,'cpu').compile()
        cfg.sim.mujoco.apply(m)
        self.data=mujoco.MjData(m)
        self.root=m.body('robot/pelvis').id
        self.decimation=cfg.decimation
        self.default=m.key_qpos[0,7:].copy()
        self.order=m.actuator_trnid[:,0]-1
        assert sorted(self.order)==list(range(29)) and abs(m.opt.timestep*self.decimation-.02)<1e-8
        names=[m.joint(i+1).name.split('/')[-1] for i in range(29)]
        self.scale=np.array([next(v for k,v in cfg.actions['joint_pos'].scale.items() if re.fullmatch(k,n)) for n in names])
        self.point_names=[m.body(i).name.removeprefix('robot/') for i in range(m.nbody)]
        self.points=np.arange(m.nbody)
        self.forces=np.zeros((m.nbody,3))
        self.offset=np.zeros_like(self.forces)
        layout=json.loads((Path(__file__).parent/'points.json').read_text())
        self.sites=np.array([m.body('robot/'+p['body'].replace('hand_mimic','wrist_yaw_link')).id for p in layout])
        self.local=np.array([p['offset'] if 'hand_mimic' not in p['body'] else [.116,0.,0.] for p in layout])
        self.models={name:Student(ROOT/'logs/ts93'/path) for name,path in MODELS.items() if (ROOT/'logs/ts93'/path/'student.pt').exists()}
        self.select(policy)

    def select(self,name):
        self.student=self.models[name]
        self.meta={'policy_alias':name,'root_height':float(self.model.key_qpos[0,2])}
        self.reset()

    def reset(self):
        m,d=self.model,self.data
        mujoco.mj_resetDataKeyframe(m,d,0)
        d.ctrl[:]=self.default[self.order]
        mujoco.mj_forward(m,d)
        self.student.reset()
        self.action=np.zeros(29)
        self.estimated_forces=np.zeros((10,3))
        self.forces.fill(0)
        self.offset.fill(0)
        self.tick=0
        self.first_fall=None

    def point_positions(self):
        return self.data.xpos+np.einsum('nij,nj->ni',self.data.xmat.reshape(-1,3,3),self.offset)

    def nearest_point(self,body,hit):
        if not self.model.body(body).name.startswith('robot/'):return None
        self.offset[body]=self.data.xmat[body].reshape(3,3).T@(hit-self.data.xpos[body])
        return body

    def nearest_site(self,body):
        d=self.data
        pos=d.xpos[self.sites]+np.einsum('nij,nj->ni',d.xmat[self.sites].reshape(-1,3,3),self.local)
        return np.linalg.norm(pos-self.point_positions()[body],axis=1).argmin()

    def step(self,desired):
        m,d=self.model,self.data
        if self.tick%self.decimation==0:
            sensor=np.concatenate((-d.xmat[self.root,6:9],d.sensor('robot/imu_ang_vel').data,
                                   d.qpos[7:]-self.default,d.qvel[6:],self.action))
            self.action,self.estimated_forces=self.student.act(sensor)
            d.ctrl[:]=(self.default+self.scale*self.action)[self.order]
        self.forces[:]=desired/max(1.,np.linalg.norm(desired)/30.)
        d.xfrc_applied[:]=0.
        for i in np.flatnonzero(self.forces.any(axis=1)):
            d.xfrc_applied[i,:3]=self.forces[i]
            d.xfrc_applied[i,3:]=np.cross(self.point_positions()[i]-d.xipos[i],self.forces[i])
        mujoco.mj_step(m,d)
        mujoco.mj_forward(m,d)
        self.tick+=1
        if self.first_fall is None and (d.qpos[2]<.30 or d.xmat[self.root,8]<.258819):
            self.first_fall=d.time
