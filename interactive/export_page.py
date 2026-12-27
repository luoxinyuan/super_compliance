"""Export the desktop simulation and estimated-force Students to docs/."""
from simulation import *
import sys
from xml.etree import ElementTree as ET
out=ROOT/'docs'
out.mkdir(exist_ok=True)
class Policy(torch.nn.Module):
    def __init__(self,student):
        super().__init__()
        self.est=student.est
        self.norm=student.norm
        self.encoder=student.encoder
        self.decoder=student.decoder
    def forward(self,history,memory,active):
        h=self.norm(history).reshape(1,-1)
        mem=torch.cat((self.est(h)*active,memory[:16]))
        z=self.encoder(torch.cat((h,mem[[0,1,2,4,8,16]].reshape(1,-1)),1)).tanh()
        return self.decoder(torch.cat((z,h),1)),mem
def export_student(name,student):
    torch.onnx.export(Policy(student).eval(),(torch.zeros(10,93),torch.zeros(17,student.force_dim),torch.ones(1)),str(out/(name+'.onnx')),input_names=['history','memory','active'],output_names=['action','updated'],opset_version=17,dynamo=False)

if sys.argv[1:2]==['--ground-student']:
    export_student('groundStudent60',Student(Path(sys.argv[2])))
    sys.exit(0)

if sys.argv[1:2]==['--response-students']:
    for slack in ('02','10','20'):
        folder=ROOT/'ground16/response16'/f'r{slack}'/'student60/ft/step_06000'
        student=Student(folder)
        assert student.force_dim==48
        export_student(f'responseStudent{slack}',student)
    sys.exit(0)

import fast_simplification as fs
s=Simulation('single60')
m=s.model
cfg=TrainConfig.from_task('SuperMimic-GenCoord-G1').env
cfg.scene.num_envs=1
scene=Scene(cfg.scene,'cpu')
scene.compile()
xml=scene.spec.to_xml()
for name,student in s.models.items():
    export_student(name,student)
# Visual meshes are rendered independently. Keep collision geometry and inertias.
root=ET.fromstring(xml)
for parent in root.iter():
    for node in list(parent):
        if node.tag=='mesh' or 'mesh' in node.attrib:
            parent.remove(node)
ET.SubElement(root,'option',timestep='.005',integrator='implicitfast',iterations='10',ls_iterations='20',cone='pyramidal')
spec=ET.tostring(root,encoding='unicode')
check=mujoco.MjModel.from_xml_string(spec)
assert check.nu==29 and check.sensor('robot/imu_ang_vel').adr[0]==0
for key in ('body_mass','body_inertia','actuator_trnid','dof_armature','actuator_gainprm','actuator_biasprm'):
    np.testing.assert_allclose(getattr(m,key),getattr(check,key),rtol=1e-5,atol=1e-7)
meta=dict(xml=spec,names=s.point_names,root=s.root,order=s.order.tolist(),scale=s.scale.tolist(),neutral=s.default.tolist(),sites=s.sites.tolist(),local=s.local.tolist(),meshes=[])
with (out/'g1.bin').open('wb') as fp:
    for i in np.flatnonzero(m.geom_group==2):
        j=m.geom_dataid[i]
        v=m.mesh_vert[m.mesh_vertadr[j]:][:m.mesh_vertnum[j]]
        f=m.mesh_face[m.mesh_faceadr[j]:][:m.mesh_facenum[j]]
        rot=np.zeros(9)
        mujoco.mju_quat2Mat(rot,m.geom_quat[i])
        v=v@rot.reshape(3,3).T+m.geom_pos[i]
        v,index=np.unique(v.round(7),axis=0,return_inverse=True)
        f=index.reshape(-1)[f].astype(np.int32)
        if len(f)>4000 and m.geom_bodyid[i] not in (15,16,17):
            v,f=fs.simplify(v,f,target_count=max(4000,int(len(f)*.15)))
        meta['meshes'].append([int(m.geom_bodyid[i]),int('black' in m.material(m.geom_matid[i]).name),len(v),len(f)])
        v.astype('<f4').tofile(fp)
        f.astype('<u4').tofile(fp)
(out/'g1.json').write_text(json.dumps(meta))
