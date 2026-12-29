"""Exploratory policy accounting on anonymized paired outcomes. Prints engineering.json."""
from pathlib import Path
import itertools as it
import numpy as np
from scipy.stats import t
import json, csv
here=Path(__file__).resolve().parent
p=here/'repeat'
a=['U0','H0','G0','H1','G1']
with np.load(p/'data.npz', allow_pickle=False) as d:
    y=d['Y'].astype(int); k=d['k']; q=d['quality']
assert y.shape==(3,4842,5,4) and np.array_equal(np.bincount(k),[1614]*3)
n=1614
def interval(x):
    assert x.shape==(4842,)
    se=(sum(x[k==j].var(ddof=1) for j in range(3))/(9*n))**.5
    hw=t.ppf(.975,n-1)*se
    return (100*np.array([x.mean(),x.mean()-hw,x.mean()+hw])).tolist()
def csvrows(name):
    with (p/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
sets={}
for s,m in enumerate(y):
    r=m[:,:,1:]
    def at(v):
        return r[:,v,range(3)].mean(axis=1)
    def gain(u,v,c):
        return r[:,u,c]-r[:,v,c]
    def pp(x):return float(x.mean()*100)
    P=at([4,2,3]); F=at([4]*3)
    U=np.mean([at(c) for c in it.permutations([4,2,3])],axis=0)
    assert np.allclose(U,r[:,[4,2,3],:].mean((1,2)))
    # Forward errors send JPEG to G0, resize to H1, both to G1.
    fw=.8*P+.2*at([2,3,4]); rv=.8*P+.2*at([3,4,2])
    resize=gain(2,4,1); combined=gain(3,4,2)
    assert np.allclose((resize+combined)/3,P-F)
    assert np.array_equal(resize,gain(1,3,1)+gain(2,1,1)-gain(4,3,1))
    simple=at([4,1,4])
    branch_1=(.8*resize+.2*gain(2,4,0))/3
    branch_2=(.8*combined+.2*gain(3,4,1))/3
    rev_1=(.8*resize+.2*gain(2,4,2))/3
    rev_2=(.8*combined+.2*gain(3,4,0))/3
    assert np.allclose(branch_1+branch_2,fw-F)
    assert np.allclose(rev_1+rev_2,rv-F)
    candidates=[(v,int(r[:,v,range(3)].sum())) for v in it.product(range(5),repeat=3)]
    caps=[]
    for cap in (1,2,3):
        ok=[(v,c) for v,c in candidates if len(set(v))<=cap]
        best=max(c for v,c in ok)
        winners=['/'.join(a[j] for j in v) for v,c in ok if c==best]
        caps.append(dict(decoders_per_key=cap,examined=len(ok),hits=best,choices=winners))
    assert [c['examined'] for c in caps]==[5,65,125]
    assert caps[2]['hits']==int(r.sum(axis=0).max(axis=0).sum())
    assert caps[0]['hits']==int(r[:,4,:].sum())
    # Check a second, independent enumeration over subsets of available configurations.
    for cap in (1,2,3):
        assert caps[cap-1]['hits']==max(int(r[:,sub,:].sum(axis=0).max(axis=0).sum())
                                          for sub in it.combinations(range(5),cap))
    rec=next(j for j in csvrows('effects.csv') if j['effect']=='V' and int(j['s'])==s)
    assert int(rec['net'])==resize.sum()+combined.sum()
    gates95=[a[j] for j in range(5) if m[:,j,0].sum()*20>=19*len(m) and
             q[s,:,j,0].mean()>=30 and q[s,:,j,1].mean()<=.10]
    sets['S'+str(s)]=dict(
        matching=interval(P-U),mix=interval(U-F),reversal_at_80=interval(rv-fw),
        forward=interval(fw-F),reverse=interval(rv-F),conditional_margin_pp=pp(P-F),
        G0_only=interval(resize/3),H1_only=interval(combined/3),
        G0_net=int(resize.sum()),H1_net=int(combined.sum()),
        G0_minus_H1_switch=interval((resize-combined)/3),
        forward_G0_minus_H1=interval(branch_1-branch_2),
        reverse_G0_minus_H1=interval(rev_1-rev_2),
        original_minus_G1H0G1=interval(P-simple),
        guidance_by_route=[interval(gain(2,1,c)) for c in range(3)],
        caps=caps,third_net=caps[2]['hits']-caps[1]['hits'],
        retrospective_limit_pp=100*(caps[2]['hits']-caps[0]['hits'])/14526,
        eligible95=gates95)
assert __debug__
print(json.dumps(sets,indent=2,allow_nan=False))
