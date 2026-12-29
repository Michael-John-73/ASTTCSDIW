"""Recompute the S0 two-strength analysis from nonidentifying score summaries.
The original three keys are fixed. Preserve source pairing and all failures.
"""
from pathlib import Path
import json
import numpy as np
from scipy.stats import beta,t
P=Path(__file__).resolve().parent
names=['JPEG Q70','Resize 0.75x']
def masks(scores,prefix):
    top=scores.max(-1)
    winner=scores.argmax(-1)
    detected=top>=36
    unique=(scores==top[...,None]).sum(-1)==1
    match=np.take_along_axis(prefix,winner[...,None],axis=-1)[...,0]
    return detected,detected & unique, winner,detected & unique & match
def interval(delta,k):
    parts=np.stack([delta[k==i] for i in range(3)])
    assert parts.shape==(3,1614)
    mu=parts.mean(1)
    sigma=np.sqrt(np.sum(parts.var(axis=1,ddof=1))/(9*1614))
    if sigma*sigma<1e-20:
        radius=np.sqrt(2*np.log(400)/4842)
    else:
        radius=t.isf(.0025,1613)*sigma
    return dict(mean_pp=float(mu.mean()*100),lower_pp=float((mu.mean()-radius)*100),
                upper_pp=float((mu.mean()+radius)*100),keys_pp=(100*mu).tolist())
def reduce_scores(f,prior):
    with np.load(f,allow_pickle=False) as a:
        s=a['agreements'];p=a['prefix_exact'];k=a['stratum']
    assert s.shape==p.shape==(16309,2,3) and s.dtype==np.uint8 and s.max()<=48
    assert p.dtype==bool and np.all(~p|(s>=32)) and np.all(p.sum(-1)<=1)
    assert np.bincount(k).tolist()==[1614]*3
    with np.load(prior,allow_pickle=False) as a:
        assert np.array_equal(a['k'],k)
        clean=a['Y'][0][:,[1,3],0]
        quality=a['quality'][0][:,[1,3]]
        baseline=a['Y'][0][:,[1,3],1:3].astype(float)
    means=np.column_stack((clean.mean(0),quality.mean(0)))
    assert means.shape==(2,3)
    eligibility=bool(np.all(means[:,0]>=.90) and np.all(means[:,1]>=30)
                     and np.all(means[:,2]<=.10) and np.all(np.abs(means[1]-means[0])<=[.02,1,.01]))
    d,u,w,a=masks(s,p)
    n=4842
    target=k[:,None,None]
    dd,uu,ww,aa=(v[:2*n].reshape(n,2,2) for v in (d,u,w,a))
    ok=aa & (ww==target)
    err=uu & (ww!=target)
    out=dict(positive_evaluations=ok.size,negative_evaluations=int(2*(1783+n)),
             gates_reused=means.tolist(),quality_pass=eligibility,threshold=36,interval=.995,cp_tail=.003125,
             routes={},negatives={})
    for j,name in enumerate(names):
        left,right=ok[:,1,j],ok[:,0,j]
        delta=left.astype(float)-right
        info=interval(delta,k)
        info.update(recovered=[int(right.sum()),int(left.sum())],
                    pct=(100*ok[:,:,j].mean(0)).tolist(),
                    detected=dd[:,:,j].sum(0).tolist(),wrong=err[:,:,j].sum(0).tolist(),
                    cells_H1_first=[int((left&right).sum()),int((left&~right).sum()),
                                    int((~left&right).sum()),int((~left&~right).sum())],
                    margin_pass=info['lower_pp']>5 if j==0 else info['upper_pp']< -5,
                    sign_pass=info['lower_pp']>0 if j==0 else info['upper_pp']<0)
        baseline_diff=baseline[:,1,j]-baseline[:,0,j]
        info['original_pp']=float(100*baseline_diff.mean())
        info['change_from_original_pp']=float(100*(delta-baseline_diff).mean())
        out['routes'][name]=info
    for domain,sl in [('generated',slice(2*n,3*n)),('natural',slice(3*n,None))]:
        values=[]
        for i in range(2):
            nd=d[sl,i];N=len(nd);x=int(nd.sum())
            assert N==(n if domain=='generated' else 1783)
            cp=float(beta.isf(.003125,x+1,N-x)) if x<N else 1.
            values.append(dict(n=N,detected=x,upper_pct=100*cp,passed=cp<=.01,accepted=int(a[sl,i].sum())))
        out['negatives'][domain]=values
    out['fpr_pass']=all(c['passed']for v in out['negatives'].values() for c in v)
    out['direction_supported']=all(x['sign_pass']for x in out['routes'].values())
    out['both_margins']=all(x['margin_pass']for x in out['routes'].values())
    out['decision']='CONSTRAINT_FAILED' if not (out['fpr_pass']and eligibility) else (
        'BOTH_MARGINS_MET' if out['both_margins'] else 'MARGINS_NOT_BOTH_MET')
    return out
if __name__=='__main__':
    print(json.dumps(reduce_scores(P/'scores.npz',P.parent/'analysis/repeat/data.npz'),indent=2,allow_nan=False))
