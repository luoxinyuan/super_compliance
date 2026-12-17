from pathlib import Path
import os,sys,subprocess,json
d=Path(sys.argv[1]).resolve()
rows=['# 双卡 Teacher–Student 测试','','64 条 force_val 轨迹，seed 11。GT 外力用于仿真和监督。Student 使用本体历史预测最近已施加的力，再拼接预测历史。三组各自重新初始化相同种子的仿真。闭环在线纠偏随状态变化，实际力序列可能不同。误差取每条有效轨迹的有效帧均值再平均。','','|控制策略|完成|关节 MAE rad|XY cm|活跃点向量误差 N|非活跃点输出 N|','|---|---|---|---|---|---|']
for name,ckpt,est in [('Teacher GT','teacher',''),('Teacher + 估计力','teacher','teacher_estimator'),('Student','student','estimator')]:
    mode='estimated' if est else 'force'
    p=d/(ckpt+'.pt')
    subprocess.run([sys.executable,'-u','evaluate_force.py',str(p)],env=dict(os.environ,MODE=mode,SEED='11',ESTIMATOR=str(d/(est+'.pt'))),check=True)
    r=json.loads(p.with_suffix(f'.flat_{mode}_11.json').read_text())
    values=[f"{r[k]:.3f}" if k in r else '—' for k in ('active_error_N','inactive_prediction_N')]
    rows.append(f"|{name}|{r['completed']}/64|{r['joint_rad']:.4f}|{100*r['xy_m']:.2f}|"+'|'.join(values)+'|')
    (d/'REPORT.md').write_text('\n'.join(rows)+'\n')
