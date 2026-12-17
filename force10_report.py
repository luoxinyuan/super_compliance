from pathlib import Path
import json,torch
d=Path('logs/official_force10_v1')
labels=json.load(open('motions/force_val/sources.json'))
lines=['# 官方 SuperMimic 10KP Teacher 评测','','## 训练同规则跟踪','','两次复测共用同一组 64 条轨迹，改变物理参数随机种子。统计首个 episode。完成指跑到末帧且没有触发高度或倾斜终止。共同帧为三种模式下都有效的时刻。先逐片段求均值，再跨片段平均。在线纠偏随状态变化，屏蔽力观测仍施力，但力序列不完全相同。','','|种子|模式|完成|关节 rad|XY cm|共同帧关节 rad|共同帧 XY cm|','|---|---|---|---|---|---|---|']
for seed in [11,12]:
 modes=['force','blind','zero']
 data=[torch.load(d/f'actor.trace_{k}_{seed}.pt',weights_only=True) for k in modes]
 m=torch.stack([x[...,0] for x in data]).all(0)
 for k,x in zip(modes,data):
  j=json.load(open(d/f'actor.repeat_{k}_{seed}.json'))
  q,xy=((x[...,1:3]*m[...,None]).sum(0)/m.sum(0)[:,None]).mean(0)
  lines.append(f"|{seed}|{k}|{j['completed']}/64|{j['joint_rad']:.4f}|{j['xy_m']*100:.2f}|{q:.4f}|{100*xy:.2f}|")
  if k=='force':
   a=x[:,[i for i,v in enumerate(labels) if v['category']=='crouch']]
   print('crouch',seed,[(t[a[:,:,0].bool()].mean().item()) for t in [(a[:,:,3]-a[:,:,4]).abs()]])
   print('range',torch.stack([z[z[:,0].bool()][:,3:5].amax(0)-z[z[:,0].bool()][:,3:5].amin(0) for z in a.transpose(0,1)]).median(0).values)
   print('fail',[(i,labels[i]['source_name']) for i,v in enumerate(labels) if x[:,i,0].sum()<v['size']-2])
print(*lines,sep='\n')
(d/'report.md').write_text('\n'.join(lines)+'\n')
rows,t=torch.load(d/'stand.pt',weights_only=True)
assert t.isfinite().all()
z=t[100];e=t[325:350].mean(0)
ls=['','force 为正常受力且可观测，blind 施力但屏蔽力观测，zero 无力且无观测。两次正常受力都在 sit_on_heels_loop_002__A034 失败。','','## 站姿固定弹簧诊断','','MJLab 独立测试，未使用参考轨迹生成引导。2 秒后开始加载，1 秒升至 120 N/m，每点上限 30 N，保持 4 秒后用 1 秒卸载。取卸载前 0.5 秒均值相对加载前的变化，再取各组中位数。每方向每档 5 次。手和基座统计到锚点距离缩短比例，转身按引导方向计正。','','|测试|锚点设置|中位响应|次数|','|---|---|---|---|']
for kind,name in [('hand','单手六向'),('base','骨盆四向'),('crouch','双手下拉'),('bend','上背前弯配骨盆约束'),('yaw','双肩转身'),('rest','零力')]:
 for x in sorted({r[3] for r in rows if r[0]==kind}):
  ix=[i for i,r in enumerate(rows) if r[0]==kind and r[3]==x]
  j=[5+rows[i][1][0] for i in ix]
  med=lambda v:f'{float(v.quantile(.5)):.1f}'
  if kind in ['hand','base']:s=med(100*(1-e[ix,j]/z[ix,j]))+'%'
  if kind=='crouch':s='骨盆下降 '+med((z[ix,2]-e[ix,2])*100)+' cm，双手下降 '+med((z[ix,16:18]-e[ix,16:18]).mean(1)*100)+' cm'
  if kind=='crouch':s+='，躯干前倾 '+med((e[ix,4]-z[ix,4]).rad2deg())+'°'
  if kind=='bend':s=med((e[ix,4]-z[ix,4]).rad2deg())+'°'
  if kind=='yaw':
   a=t[325:350,ix,3]-z[ix,3]
   s=med(torch.atan2(a.sin(),a.cos()).mean(0).rad2deg()*torch.tensor([rows[i][-1][2] for i in ix]))+'°'
  if kind=='rest':s='水平漂移 '+med((e[ix,:2]-z[ix,:2]).norm(dim=1)*100)+' cm'
  ls.append(f'|{name}|{str(x)+"°" if x>=1 else str(round(x*100))+" cm"}|{s}|{len(ix)}|')
ls+=['',f'10 秒内骨盆高度始终不低于 30 cm 的有 {int((t[:,:,2].amin(0)>=.3).sum())}/305。该检查仅用于排查跌倒。仿真出现线搜索迭代上限提示，结果供诊断，不能直接等同于旧版 IsaacLab 测试。']
print(*ls,sep='\n')
with open(d/'report.md','a') as f:f.write('\n'.join(ls)+'\n')
