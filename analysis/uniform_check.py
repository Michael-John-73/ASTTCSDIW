"""Check the descriptive uniform-cost contrast and the arithmetic in Figure 1."""
import csv,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
def rows(f):
    with (root/f).open(encoding="utf-8-sig") as h:
        return list(csv.DictReader(h))
B=['U0','H0','G0','U1','H1','G1']
names=['clean','jpeg','resize','combined']
out={}
r=rows("repeat/candidates.csv")
with np.load(root/'repeat/data.npz',allow_pickle=False) as z:
    for j in [-1,0,1,2]:
        a=rows("development_candidates.csv") if j<0 else [x for x in r if x['s']==str(j)]
        assert [x['arm'] for x in a]==B
        n=np.array([[int(x[t]) for t in names] for x in a])
        q=np.array([[float(x[t]) for t in ['psnr_db','lpips']] for x in a])
        if j>=0:
            assert np.array_equal(z['B_y'][j].sum(axis=0),n)
            assert np.allclose(z['B_quality'][j].mean(axis=0),q,atol=1e-7,rtol=0)
        else:
            assert all(int(x['n'])==100 for x in a)
        delta=n[3]-n[0]
        gaps=q[3]-q[0]
        assert abs(delta[0])<=2 and abs(gaps[0])<=1 and abs(gaps[1])<=.01
        assert delta[1]>0>delta[2] and delta[3]>0
        out['original' if j<0 else f'S{j}']=dict(U0=n[0].tolist(),U1=n[3].tolist(),difference_pp=delta.tolist(),psnr_db_lpips=gaps.tolist())
    y=z['Y'][0].astype(int)
    assert y.shape==(4842,5,4)
    a=y[:,4,1:]
    b=np.column_stack((a[:,0],y[:,2,2],y[:,3,3]))
    d=b-a
    assert (int(a.sum()),int(b.sum()))==(6708,7029)
    assert d.sum(0).tolist()==[0,306,15]
    out['figure1']=dict(default=int(a.sum()),rule=int(b.sum()),gained=(d==1).sum(0).tolist(),lost=(d==-1).sum(0).tolist(),net=d.sum(0).tolist(),gain_pp=100*d.mean())
print(json.dumps(out,indent=2))
