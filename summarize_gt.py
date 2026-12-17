import torch,json
from pathlib import Path
d=json.loads((Path.home()/'force_mimic_exp3/data/pilot/val/sources.json').read_text())
lines=['# 官方 SuperMimic 纯 GT 跟踪复测','','同一组 64 条验证轨迹，每类 8 条，50 Hz，种子 11、12、13。物理参数随机化，固定片段初态。无外力。错配时只将 actor 的参考片段循环移位，按原片段评分及终止。共同帧只统计两组同时有效的时刻，先对每条轨迹平均，再对试次平均。','','|种子|正确完成|错配完成|关节 MAE rad|基座 XY cm|正确共同帧 rad|错配共同帧 rad|','|---|---|---|---|---|---|---|']
allx=[]
for seed in [11,12,13]:
 a,b=[torch.load(f'snapshots/check_{seed}_{m}.pt',map_location='cpu',weights_only=True) for m in range(2)]
 torch.testing.assert_close(a['initial'],b['initial'])
 x,y=a['trace'],b['trace']
 v=x[:,:,0]*y[:,:,0]
 def avg(z,w):return (z*w).sum(0)/w.sum(0).clamp_min(1)
 cols=torch.stack([a['complete'],b['complete'],avg(x[:,:,1],x[:,:,0]),100*avg(x[:,:,2],x[:,:,0]),avg(x[:,:,1],v),avg(y[:,:,1],v),x[:,:,3].sum(0),x[:,:,4].sum(0),x[:,:,0].sum(0)],1)
 assert (v.sum(0)>0).all()
 allx.append(cols)
def row(name,z):
 return f'|{name}|{int(z[:,0].sum())}/{len(z)}|{int(z[:,1].sum())}/{len(z)}|'+ '|'.join(f'{w:.4f}' for w in z.mean(0)[2:6])+'|'
for i,x in enumerate(allx):lines.append(row(i+11,x))
z=torch.cat(allx)
lines.append(row('合计',z))
lines+=['','|动作类别|完成数|关节 rad|基座 XY cm|高度越界|倾斜越界|','|---|---|---|---|---|---|']
for k in sorted(set(r['category'] for r in d)):
 s=z[torch.tensor([r['category']==k for r in d]*3)]
 lines.append(f'|{k}|{int(s[:,0].sum())}/24|{s[:,2].mean():.4f}|{s[:,3].mean():.2f}|{int(s[:,6].sum())}|{int(s[:,7].sum())}|')
lines+=['','## 至少一次未完成的轨迹','']
for i,s in enumerate(torch.stack(allx).transpose(0,1)):
 if s[:,0].sum()<3:lines.append(f"- {i} {d[i]['category']} {d[i]['subtype']} {d[i]['dataset']} {d[i]['source_name']}，完成 {int(s[:,0].sum())}/3")
print(*lines,sep='\n')
print(z.mean(0),z.sum(0))
Path('GT_RESULTS.md').write_text('\n'.join(lines)+'\n')
