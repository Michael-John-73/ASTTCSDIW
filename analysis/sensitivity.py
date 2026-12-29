"""Post hoc sensitivity checks. Run with Python 3.10+, NumPy and SciPy."""
from pathlib import Path
import csv, json, math
import numpy as np
from scipy.stats import beta, binom, t
assert __debug__
s=Path(__file__).resolve().parent
def read(name):
    return json.loads((s/name).read_text(encoding='utf-8-sig'))
def rows(name):
    with (s/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
design=read('design.json')
raw=read('sensitivity_inputs.json')
mom=read('paired_moments.json')
costs=rows('costs.csv')
n=1614
N=3*n
assert design['conditions']==['clean','jpeg','resize','combined']

def cp(x,n):
    alpha=design['gates']['FPR_alpha']/design['gates']['cells']
    return float(100*beta.isf(alpha,x+1,n-x))

def calibration():
    # Threshold = 1 + second-largest score, then take the larger domain threshold.
    hist=raw['calibration']
    assert set(hist)=={'natural','generated'}
    assert all(len(h)==49 and sum(h)==1000 for h in hist.values())
    assert all(d['rank']==999 and d['n']==1000 for d in design['calibration']['domains'].values())
    tau={d:1+int(np.searchsorted(np.cumsum(v),999)) for d,v in hist.items()}
    assert set(tau.values())=={design['calibration']['threshold']}=={36}
    def cdf(a):
        return math.prod(float(binom.cdf(1,1000,sum(h[a:])/1000)) for h in hist.values())
    cuts={str(a):{d:sum(v[a:]) for d,v in hist.items()} for a in (34,35,36)}
    boot=dict(at36=100*(cdf(36)-cdf(35)),at_most35=100*cdf(35),at_most34=100*cdf(34),above36=100*(1-cdf(36)))
    tab={}
    for a in [35,36,37]:
        cells={}
        for row in rows('fpr.csv'):
            d,c=row['domain'],row['condition']
            h=raw['negative'][d][c]
            assert len(h)==49 and int(row['n'])==sum(h)
            x=sum(h[a:])
            upper=cp(x,sum(h))
            if a==36:
                assert int(row['detection_false_positives'])==x
                assert abs(upper-100*float(row['cp_upper']))<1e-9
            cells[d+'_'+c]=dict(n=sum(h),x=x,upper_pct=upper,within_limit=upper<=1.)
        assert len(cells)==8
        tab[str(a)]=cells
    return dict(threshold=tau,calibration_at_or_above=cuts,resampling_pct=boot,negative_cells=tab,
                natural_clean_eight_pct=cp(8,1783))

def vec(**kw):
    v=np.zeros(len(mom['components']))
    for name,z in kw.items():
        v[mom['components'].index(name)]=z
    return v

def estimate(v,omit=None):
    # Within-stratum source variance followed by equal weighting of retained strata.
    means=[]
    variances=[]
    for k in mom['strata']:
        if k['key']==omit:continue
        assert k['n']==n
        b=v@k['sums']
        means.append(b/n)
        variances.append((v@k['cross_products']@v-b*b/n)/(n-1))
    delta=100*np.mean(means)
    se=100*math.sqrt(sum(variances)/n)/len(means)
    r=t.isf(.025,n-1)*se
    return list(map(float,[delta,delta-r,delta+r]))

def strata():
    fits=[r for r in costs if r['kind']=='fit']
    cells={(int(r['key']),r['arm']) for r in fits}
    assert len(fits)==len(cells)==15 and {int(r['updates']) for r in fits}=={50}
    assert cells=={(k,a) for k in range(3) for a in design['arms']}
    contrasts=dict(J=vec(J=1),R=vec(R=1),V=vec(G0r=1,H1d=1)/3,W=vec(W3=1)/3,T=vec(T3=1)/3)
    omitted={str(k):{name:estimate(v,k) for name,v in contrasts.items()} for k in range(3)}
    return dict(fits=len(fits),fits_per_key_configuration=1,retained_sources=2*n,omitted=omitted)

def composition():
    j,r,d=vec(G0j=1),vec(G0r=1),vec(G0d=1)
    contrasts=dict(jpeg=j,resize=r,combined=d,add_jpeg_after_resize=d-r,prepend_resize_to_jpeg=d-j)
    values={k:estimate(v) for k,v in contrasts.items()}
    net={k:round(x[0]*N/100) for k,x in values.items()}
    return dict(net=net,pp_95=values)

def timings():
    data=[a for a in costs if a['kind']=='insert']
    assert len(data)==30
    result={}
    for mode,summary in raw['timer_ms'].items():
        a=[r for r in data if r['mode']==mode]
        m=sum(int(r['images']) for r in a)
        assert len(a)==15 and m==summary['n']
        total=1000*math.fsum(float(r['sum_insert_s']) for r in a)
        assert abs(total-summary['sum_ms'])<1e-6
        def weighted(key):
            return math.fsum(int(r['images'])*float(r[key]) for r in a)/m
        avg=total/m
        switch=weighted('mean_switch_ms')
        load=1000*math.fsum(float(r['load_total_s'] or 0) for r in a)/m
        assert abs(avg-weighted('mean_insert_ms'))<1e-8
        assert abs(avg-load-switch-weighted('mean_insert_excl_load_switch_ms'))<1e-8
        def percentile(p):
            lo,x,y=summary['ranks'][str(p)]
            idx,rem=divmod((m-1)*p,100)
            assert lo==idx+1 and y>=x
            return x+(y-x)*rem/100
        result[mode]=dict(calls=m,sources=m//5,mean_ms=avg,median_ms=percentile(50),p95_ms=percentile(95),
                          switch_ms=switch,included_load_ms=load if mode=='reload' else None,
                          timed_loads=sum(int(r['measured_load_calls']) for r in a))
    assert sum(k['calls'] for k in result.values())==24210
    return result

if __name__=='__main__':
    print(json.dumps(dict(calibration=calibration(),strata=strata(),composition=composition(),
                          timings=timings()),indent=2,allow_nan=False))
