import torch
from supermimic.force import schedule,regulate,advance,observe,penalty

def test_schedule():
    assert schedule(0)==schedule(.1)==0 and schedule(8/15)==schedule(1)==1
    assert .4<schedule(.31)<.6

def test_budget():
    torch.manual_seed(1)
    x=torch.zeros(64,10,3)
    prev=x.clone()
    for i in range(64):
        cache=torch.zeros_like(x)
        cache[:,(torch.arange(3)+i//8)%10]=torch.randn(64,3,3)
        y=torch.randn_like(x)
        v=torch.randn_like(x)
        seq,mask=regulate(prev,cache,y,v,x,x)
        assert (seq.norm(dim=-1).sum(-1)<=60.0001).all()
        assert (seq.norm(dim=-1)<=30.0001).all()
        assert ((seq.norm(dim=-1)>1e-5).sum(-1)<=3).all()
        assert (torch.diff(torch.cat((prev[None],seq)),dim=0).norm(dim=-1)<=.75001).all()
        assert torch.isfinite(seq).all()
        prev=seq[-1]
    assert mask.sum()==192

def test_force_and_cost():
    x=torch.zeros(2,10,3)
    c=x.clone();c[:,1,0]=.2
    ref=x.clone();ref[:,1,0]=.01
    seq,m=regulate(x,c,ref,x,x,x)
    torch.testing.assert_close(seq[-1,:,1,0],torch.full((2,),1.4))
    torch.testing.assert_close(penalty(x,ref,m),torch.full((2,),.00375))
    assert not penalty(ref,ref,m).any()
    h=torch.zeros(2,17,30)
    h=advance(h,torch.eye(3).expand(2,3,3),seq[-1])
    torch.testing.assert_close(observe(h)[:,3],torch.full((2,),.14))
    assert observe(h).shape==(2,180)

def test_flat():
    import json,numpy as np
    from pathlib import Path
    sets=[]
    for split in ('train','val'):
        p=Path('motions/force_'+split)
        clips=json.loads((p/'sources.json').read_text())
        sets.append({(x['dataset'],x['source_name'].replace('_M.csv','.csv')) for x in clips})
        f=np.load(p/'forces.npy',mmap_mode='r')
        ends=np.load(p/'motion_ends.npy')
        assert np.array_equal(np.diff(ends,prepend=0),[x['size'] for x in clips])
        assert len(f)==ends[-1] and not f[np.r_[0,ends[:-1]]].any()
        for i in range(0,len(f),200000):
            part=f[i:i+200000].astype('f')
            assert np.isfinite(part).all()
            assert ((np.linalg.norm(part,axis=-1)>1e-6).sum(-1)<=3).all()
    assert not sets[0]&sets[1]
