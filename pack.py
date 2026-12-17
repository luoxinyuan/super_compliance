"""Convert the existing Exp3 motion-only splits to official MJLab packed arrays."""
import json, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
source=Path.home()/'force_mimic_exp3/data'
xml=root/'mjlab_research/src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml'
names=[n.attrib['name'] for n in ET.parse(xml).findall('.//worldbody//joint')]
assert len(names)==29
for split in sys.argv[1:]:
    folders=sorted((source/'full/train').glob('rank*')) if split=='full' else [source/'pilot'/split]
    if split=='full': assert len(folders)==6
    dst=root/'motions'/split
    dst.mkdir(parents=True,exist_ok=False)
    ends=[]; labels=[]; shards=[]
    for folder in folders:
        meta=json.loads((folder/'meta_motion.json').read_text())
        assert meta['fps']==50 and meta['starts']==[0]+meta['ends'][:-1]
        assert sorted(meta['joint_names'])==sorted(names)
        start=ends[-1] if ends else 0
        ends.extend(start+i for i in meta['ends'])
        labels.extend(f'{folder.name}_{i}' for i in range(len(meta['ends'])))
        shards.append((folder,start,ends[-1],[meta['joint_names'].index(n) for n in names]))
    assert min(np.diff([0]+ends))>=2
    for k,d in dict(root_pos_w=3,root_quat_w=4,root_lin_vel_w=3,root_ang_vel_w=3,joint_pos=29,joint_vel=29).items():
        out=np.lib.format.open_memmap(dst/(k+'.npy'),mode='w+',dtype='float32',shape=(ends[-1],d))
        for folder,start,end,order in shards:
            x=np.memmap(folder/'_tensordict'/(k+'.memmap'),dtype='float32',mode='r').reshape(end-start,d)
            for i in range(0,len(x),100000):
                a=x[i:i+100000]
                if d==29:a=a[:,order]
                if d==4:assert np.max(abs(np.linalg.norm(a,axis=1)-1))<.002
                assert np.isfinite(a).all()
                y=out[start+i:start+i+len(a)]
                y[:]=a
                if k=='root_pos_w':y[:,2]+=.03540915
        out.flush()
    np.save(dst/'motion_ends.npy',ends)
    np.save(dst/'fps.npy',50)
    for f,v in [('joint_names',names),('motion_names',labels)]:
        (dst/(f+'.json')).write_text(json.dumps(v))
    print(split,len(ends),ends[-1],flush=True)
