"""Print current training progress and completed flat-ground validation runs."""
from pathlib import Path
import json,sys,re,statistics
d=Path(sys.argv[1] if len(sys.argv)>1 else 'logs/official_force10_v1')
log=(d/'train.log').read_text(errors='ignore')
s=re.findall(r'Learning iteration (\d+)/1200',log)
if s:
 print('steps',int(s[-1])*10)
 def values(k):return [float(x) for x in re.findall(re.escape(k)+r':\s+([\d.-]+)',log)]
 for key in ('Policy/reward','Loss/state','Force/alpha','Force/total_N','Force/peak_N','Force/points','Policy/grad_norm'):
  v=values(key)
  if v:print(key,v[-1])
 t=values('Iteration time')
 if len(t)>6:print('minutes remaining',round(statistics.median(t[-25:])*(1200-int(s[-1]))/60,1))
print((d/'status').read_text().strip())
for p in sorted(d.glob('actor.flat*.json')):
 x=json.loads(p.read_text());print(x['mode'],x['completed'],x['joint_rad'],x['xy_m'])
