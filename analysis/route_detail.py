"""Post hoc paired diagnostics. Reads the anonymous observations only. No fitting or new observations."""
from pathlib import Path
from itertools import permutations, product
import json
import numpy as np
from scipy.stats import t

base=Path(__file__).resolve().parent
with np.load(base/'repeat/data.npz',allow_pickle=False) as f:
    Y=f['Y'].astype(np.int16)
    key=f['k']
    B=f['B_y'].astype(np.int16)
    Bq=f['B_quality']
assert Y.shape==(3,4842,5,4) and B.shape==(3,100,6,4)
assert np.bincount(key).tolist()==[1614]*3
assert np.isin(Y,[0,1]).all() and np.isin(B,[0,1]).all()
arms=['U0','H0','G0','H1','G1']
dev=['U0','H0','G0','U1','H1','G1']
original=('G1','G0','H1')
swapped=('H1','G0','G1')
practical=('G1','G0','G1')
constant=('G1','G1','G1')
def paired(x):
    """Returns mean and unadjusted limits in pp, conditional on fits and choices."""
    assert x.shape==(4842,)
    v=np.stack([100*x[key==k] for k in range(3)])
    m=v.mean()
    radius=t.ppf(.975,1613)*np.sqrt(v.var(axis=1,ddof=1).sum()/(9*1614))
    return [float(m),float(m-radius),float(m+radius)]
ans={}
for s in range(3):
    r=Y[s,:,:,1:]
    def obs(rule):
        return r[:,[arms.index(x) for x in rule],np.arange(3)]
    def rate(rule):return obs(rule).mean(1)
    def hits(rule):return int(obs(rule).sum())
    A=rate(original)
    F=rate(constant)
    Z=(A+rate(swapped))*.5
    U=sum(rate(rule) for rule in permutations(original))/6
    # Three one-route distinctions, each retaining the original decoder on that route.
    fixed = [sum(rate(p) for p in permutations(original) if p[c]==original[c])/2 for c in range(3)]
    assert np.allclose(Z,fixed[1])
    singles=dict(jpeg=paired(fixed[0]-U),resize=paired(fixed[1]-U),combined=paired(fixed[2]-U),
                 resize_minus_jpeg=paired(Z-fixed[0]),resize_minus_combined=paired(Z-fixed[2]))
    assert np.allclose(U,r[:,[4,2,3],:].mean(axis=(1,2)))
    assert np.allclose((Z-U)+(A-Z)+(U-F),A-F)
    assert np.allclose(A-Z,(r[:,4,0]-r[:,3,0]-r[:,4,2]+r[:,3,2])/6)
    assert np.allclose(A-rate(practical),(r[:,3,2]-r[:,4,2])/3)
    h=r[:,1,1]-r[:,3,1]
    g=r[:,2,1]-r[:,4,1]
    wr=r[:,1,1]-r[:,0,1]
    tr=r[:,2,1]-r[:,1,1]
    gr=r[:,4,1]-r[:,3,1]
    ur=r[:,0,1]-r[:,4,1]
    d=r[:,3,2]-r[:,4,2]
    assert np.array_equal(g,h+tr-gr) and np.array_equal(g,ur+wr+tr)
    assert np.allclose((g+d)/3,A-F)
    bridge={k:int(v.sum()) for k,v in zip(['H0-H1','G0-H0','G1-H1','G0-G1','U0-G1','H0-U0','H1-G1_combined'],[h,tr,gr,g,ur,wr,d])}
    # Identify all eligible development ties, without using any evaluation outcome.
    clean=B[s,:,:,0].sum(0)
    q=Bq[s].mean(0)
    allowed=(clean>=90)&(q[:,0]>=30)&(q[:,1]<=.1)
    assert allowed.all()
    score=B[s,:,:,1:].sum(0)
    assert [dev[i] for i in np.flatnonzero(score.sum(1)==score.sum(1).max())]==['G1']
    tops=[[dev[i] for i in np.flatnonzero(allowed & (c==c[allowed].max()))] for c in score.T]
    rules=list(product(*tops))
    ties=[dict(mapping='/'.join(rule),net=hits(rule)-hits(constant),gain=paired(rate(rule)-F)) for rule in rules]
    ans['S'+str(s)]=dict(hits={'/'.join(rule):hits(rule) for rule in permutations(original)},
      single_distinctions=singles,matching=paired(A-U),resize_first=paired(Z-U),remaining=paired(A-Z),
      swap=paired(A-rate(swapped)),third_decoder=paired(A-rate(practical)),
      bridge_counts=bridge,change_of_resize_advantage=paired(g-h),
      guidance_vs_schedule_increment=paired((g-h)/3),
      development_ties=ties,assigned=ties[0]['mapping'],
      available_gain_range_pp=[op(x['gain'][0] for x in ties) for op in (min,max)])
print(json.dumps(ans,indent=2,allow_nan=False))
