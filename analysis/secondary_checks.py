"""Reproduce Table 9 with no individual records, model or images."""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import t

folder = Path(__file__).resolve().parent
def load(name):
    return json.loads((folder/name).read_text(encoding="utf-8-sig"))

joint = load("joint_detection.json")
moments = load("paired_moments.json")
with (folder/"counts.csv").open(encoding="utf-8-sig",newline="") as stream:
    rows = list(csv.DictReader(stream))
routes = joint["routes"]
assert routes == ["jpeg","resize","combined"]
n = 1614
N = 3*n
crit = float(t.isf(.025, n-1))

def interval(delta, variances):
    """Percentage points. Each variance is for one source within a key."""
    assert len(variances)==3
    radius = crit*np.sqrt(sum(variances)/(9*n))
    return [float(100*a) for a in (delta,delta-radius,delta+radius)]

def variance(total,ss):
    return (ss-total**2/n)/(n-1)

def pair(key,route,a,b):
    row, = (r for r in rows if r["kind"]=="pair" and r["stratum"]==str(key)
            and r["arm_a"]==a and r["arm_b"]==b and r["condition"]==route)
    arr = np.array([int(row[j]) for j in ("n11","n10","n01","n00")])
    assert arr.sum()==n
    return arr

def totals(policy):
    result = []
    for arm,route in zip(policy,routes):
        row, = (r for r in rows if r["kind"]=="positive" and r["stratum"]=="all"
                and r["arm_a"]==arm and r["condition"]==route)
        result.append(int(row["recovered"]))
    return np.array(result)

def common():
    # Rows and columns are miss, detection without recovery, exact recovery.
    mats = np.array([k["matrices"] for k in joint["strata"]])
    assert mats.shape==(3,3,3,3) and np.all(mats.sum((2,3))==n)
    allcells = mats.sum((0,1))
    z = int(allcells[1:,1:].sum())
    net = int(allcells[1,2]-allcells[2,1])
    delta = net/z
    variances = []
    for j,key in enumerate(joint["strata"]):
        x,y,f = np.array(key["x_y_frequency"]).T
        m = mats[j].sum(0)
        assert key["key"]==j and f.sum()==n and np.all(np.abs(x)<=y) and np.all(y<=3)
        assert x@f==m[1,2]-m[2,1] and y@f==m[1:,1:].sum()
        v = (x-delta*y)/(z/N)
        variances.append(variance(v@f, (v*v)@f))
    first, ref = int(allcells[1:,2].sum()),int(allcells[2,1:].sum())
    assert np.array_equal(mats.sum((0,2))[:,2],totals(["G1","G0","H1"]))
    assert np.array_equal(mats.sum((0,3))[:,2],totals(["G1"]*3))
    return dict(matrix=allcells.tolist(), joint_by_route=mats[:,:,1:,1:].sum((0,2,3)).tolist(),
                denominator=z,first=first,reference=ref,first_pct=100*first/z,reference_pct=100*ref/z,
                net=net,pp_95=interval(delta,variances))

def simpler():
    # Each stored component here is measured against G1 on its own route.
    c = moments["components"]
    w = np.zeros(len(c),dtype=int)
    w[[c.index(i) for i in ("G0r","H0r","H1d")]] = [1,-1,1]
    net = 0
    variances = []
    for j,k in enumerate(moments["strata"]):
        assert k["n"]==n and k["key"]==j
        total = int(w@k["sums"])
        ss = int(w@k["cross_products"]@w)
        net += total
        variances.append(variance(total,ss)/9)
    a = totals(["G1","G0","H1"])
    b = totals(["G1","H0","G1"])
    assert sum(a-b)==net
    return dict(denominator=3*N,first=int(sum(a)),reference=int(sum(b)),
                by_route=(a-b).tolist(),net=net,pp_95=interval(net/(3*N),variances))

def guidance():
    results = {}
    for route in routes:
        cells = np.array([pair(k,route,"G0","H0") for k in range(3)])
        both,gain,loss,_ = map(int,cells.sum(0))
        net = gain-loss
        variances = [variance(g-l,g+l) for _,g,l,_ in cells]
        results[route] = dict(denominator=N,first=both+gain,reference=both+loss,
                             gain=gain,loss=loss,net=net,pp_95=interval(net/N,variances))
    assert sum(a["net"] for a in results.values())==sum(k["sums"][moments["components"].index("T3")] for k in moments["strata"])
    return results

if __name__=="__main__":
    print(json.dumps(dict(common=common(),full_less_reduced=simpler(),guidance=guidance(),
                          interval="Unadjusted exploratory paired 95%, df 1613, fixed keys"),indent=2))
