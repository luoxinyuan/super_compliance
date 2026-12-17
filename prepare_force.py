"""Pack disjoint flat-ground splits and aligned force arrays without modifying inputs."""
import numpy as np,json,re,hashlib
from pathlib import Path
from collections import Counter
root=Path.home()/'force_mimic_exp3/data'
def read(p):return json.loads(p.read_text())
def source(r):return r['dataset']+'/'+r['source_name'].replace('_M.csv','.csv')
def terrain(r):
 return re.search(r'\d+cm_box|stairs?|ladder|stepdown|sit_on_chair|sit_on_bench|climbing|platform|bleacher',r['source_name'].lower())
rows=[];offset=0;forces=[]
layout=read(root/'full/cache0/manifest.json')['points']
for i in range(6):
 p=root/f'full/train/rank{i}';cache=root/f'full/cache{i}';meta=read(p/'meta_motion.json')
 man=read(cache/'manifest.json')
 assert man['points']==layout and man['source_sha256'][0]==hashlib.sha256((p/'meta_motion.json').read_bytes()).hexdigest()
 assert np.array_equal(np.load(cache/'offsets0.npy'),meta['starts'])
 f=np.load(cache/'forces0.npy',mmap_mode='r');assert len(f)==meta['ends'][-1]
 forces.append(f)
 b=np.memmap(p/'_tensordict/body_pos_w.memmap',mode='r',dtype='f').reshape(-1,len(meta['body_names']),3)
 for r in read(p/'provenance.json'):
  j=r['motion_id'];a,z=r['start'],r['end'];assert (a,z)==(meta['starts'][j],meta['ends'][j])
  r.update(shard=i,frame=a+offset,size=z-a)
  if not terrain(r) and '_M.csv' not in r['source_name'] and re.search(r'/squat_|crouch.*(pick|loot)|pick.*crouch',r['source_name'].lower()) and z-a>=200:
   x=b[a:z];h=x[:,0,2];feet=x[:,[6,12],2];hands=x[:,[30,31]]-x[:,0:1]
   if feet.max()<.055 and np.ptp(h)>.18:
    r['window']=int(np.argmax(abs(h[120:]-h[:-120]))-40);r['window']=min(max(0,r['window']),len(x)-200)
    sl=slice(r['window'],r['window']+200)
    r.update(drop=float(np.ptp(h[sl])),arm=float(np.ptp(hands[sl],axis=0).max()),foot_max=float(feet[sl].max()))
  rows.append(r)
 offset+=len(f)
assert offset==len(np.load('motions/full/joint_pos.npy',mmap_mode='r'))
val=read(root/'pilot/val/sources.json')
vmeta=read(root/'pilot/val/meta_motion.json')
for i,r in enumerate(val):r.update(shard=-1,frame=vmeta['starts'][i],size=vmeta['ends'][i]-vmeta['starts'][i])
reserved={source(r) for r in val}
sq=sorted((r for r in rows if r.get('drop',0)>.30 and '/squat_' in r['source_name']),key=lambda r:r['source_name'])
mix=sorted((r for r in rows if r.get('drop',0)>.16 and '/squat_' not in r['source_name']),key=lambda r:-r['arm'])
print('candidates',len(sq),len(mix),flush=True)
for i,r in enumerate(val):
 if terrain(r):
  pool=sq if r['category']=='crouch' else mix
  new=next(x for x in pool if source(x) not in reserved)
  reserved.add(source(new))
  val[i]=dict(new,category=r['category'],subtype='squat' if pool is sq else 'reach+crouch',frame=new['frame']+new['window'],size=200)
  print(i,new['source_name'],new['drop'],new['foot_max'],flush=True)
train=[r for r in rows if not terrain(r) and source(r) not in reserved]
assert not ({source(r) for r in train}&reserved)
assert read(root/'pilot/cache/manifest.json')['points']==layout
assert np.array_equal(np.load(root/'pilot/cache/offsets1.npy'),read(root/'pilot/val/meta_motion.json')['starts'])
forces.append(np.load(root/'pilot/cache/forces1.npy',mmap_mode='r'))
base=np.cumsum([0]+[len(f) for f in forces[:-1]]).tolist();base[-1]=0
for name,clips in [('force_val',val),('force_train',train)]:
 dst=Path('motions')/name;dst.mkdir(exist_ok=True)
 ends=np.cumsum([r['size'] for r in clips]);n=int(ends[-1])
 np.save(dst/'motion_ends.npy',ends);np.save(dst/'fps.npy',50)
 for k,v in [('points',layout),('sources',clips),('joint_names',read(Path('motions/full/joint_names.json'))),('motion_names',[str(i)+'_'+r['source_name'] for i,r in enumerate(clips)])]:
  (dst/(k+'.json')).write_text(json.dumps(v))
 for key in ['forces','root_pos_w','root_quat_w','root_lin_vel_w','root_ang_vel_w','joint_pos','joint_vel']:
  if key!='forces':
   inputs=[np.load(f'motions/{s}/{key}.npy',mmap_mode='r') for s in ['full','val']]
  shape=(10,3) if key=='forces' else inputs[0].shape[1:]
  out=np.lib.format.open_memmap(dst/(key+'.npy'),mode='w+',dtype='f2' if key=='forces' else 'f4',shape=(n,*shape))
  for r,end in zip(clips,ends):
   j=r['shard'];f=r['frame'];l=r['size']
   if key=='forces':
    a=f-base[j];out[end-l:end]=forces[j][a:a+l];out[end-l]=0
   else:out[end-l:end]=inputs[int(j==-1)][f:f+l]
  out.flush();del out
 print(name,len(clips),n,n/180000,Counter(r['dataset'] for r in clips),flush=True)
print('excluded',sum(bool(terrain(r)) for r in rows),len(rows)-len(train))
