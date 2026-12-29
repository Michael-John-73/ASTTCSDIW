"""Secondary, descriptive analysis of the frozen PAPER7 comparisons.
Python 3.10+, standard library only. Print JSON. No training, selection or inference.
"""
import csv
import json
from pathlib import Path
from itertools import permutations, product
from fractions import Fraction as F
from math import isclose, sqrt, log

if not __debug__:
    raise RuntimeError("Run without -O")
base = Path(__file__).resolve().parent

def rows(name):
    with (base / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def one(records, **kwargs):
    out = [r for r in records if all(r[k] == v for k, v in kwargs.items())]
    assert len(out) == 1, kwargs
    return out[0]

def check(a, b):
    assert isclose(float(a), float(b), rel_tol=1e-11, abs_tol=1e-11), (a,b)

def avg(vals):
    vals = list(vals)
    return sum(vals) / len(vals)

def pp(x):
    return round(float(x)*100, 9)

def label(x):
    return "/".join(x)

dev = json.loads((base / "development.json").read_text("utf-8-sig"))
cs, eff, op, quality, cost = map(rows, ("counts","effects","policies","quality","costs"))
routes = ("jpeg", "resize", "combined")
assign = tuple(dev["policy"][c] for c in routes)
fixed = dev["constant"]
assert assign == ("G1","G0","H1") and fixed == "G1"
assert tuple(dev["route_rankings"][c][0] for c in routes) == assign
assert dev["ranking"][0] == fixed
arms = ("U0","H0","G0","H1","G1")
keys = ("0","1","2")
panels = {}
for key in (*keys,"all"):
    sub = [r for r in cs if r["stratum"] == key and r["condition"] in routes]
    n = 4842 if key == "all" else 1614
    den = n*3
    p = {}
    for a,c in product(arms,routes):
        cell = one(sub,kind="positive",arm_a=a,condition=c)
        assert int(cell["n"]) == n
        p[a,c] = int(cell["recovered"])
    pairs = {}
    for r in sub:
        if r["kind"] != "pair":
            continue
        a,b,c = (r[k] for k in ("arm_a","arm_b","condition"))
        both,win,loss,none = (int(r[k]) for k in ("n11","n10","n01","n00"))
        assert both+win == p[a,c] and both+loss == p[b,c] and both+win+loss+none == n
        assert (a,b,c) not in pairs
        pairs[a,b,c] = win
        pairs[b,a,c] = loss
    def hits(assignment):
        return sum(p[a,c] for a,c in zip(assignment,routes,strict=True))
    default = hits((fixed,)*3)
    net = hits(assign)-default
    perm = {label(v):hits(v) for v in permutations(assign)}
    independent = F(sum(perm.values()),6)
    assert independent == F(sum(hits((a,)*3) for a in assign),3)
    match = hits(assign)-independent
    mix = independent-default
    assert match+mix == net
    branch = {a:dict(won=pairs[a,fixed,c],lost=pairs[fixed,a,c],
                     net=p[a,c]-p[fixed,c]) for a,c in zip(assign[1:],routes[1:])}
    assert sum(x["net"] for x in branch.values()) == net
    # A forward error cycle preserves the number of uses of each decoder.
    # For resize, count G0-only vs G1 and subtract at most all H1-only vs G1.
    available = [pairs["G1","G0","jpeg"],
                 max(0,pairs["G0","G1","resize"]-pairs["H1","G1","resize"]),
                 pairs["H1","G1","combined"]]
    panels[key] = dict(n=n, fixed=default, permutations=perm, planned=hits(assign),
        independent_pct=pp(independent/den), matching_pp=pp(match/den),
        mix_pp=pp(mix/den), net_pp=pp(F(net,den)), branch=branch,
        lower_counts_forward_losses=available)
    if key != "all":
        continue
    for name in perm:
        assert perm[name] == sum(panels[k]["permutations"][name] for k in keys)
    j,r = (F(p["H1",c]-p["H0",c],n) for c in routes[:2])
    projection = one(eff,effect="J-R")
    check(j-r, projection["estimate"])
    check(F(net,den),one(eff,effect="V")["estimate"])
    check(F(net,den),one(op,kind="primary")["gain"])
    check(independent/den, next(x["recovery"] for x in op if x["kind"]=="sensitivity" and
                                 abs(float(x["q"])-1/3)<1e-10))
    quality_check = {}
    for field in ("clean_rate","psnr_db","lpips"):
        def mean_field(combo):
            return avg(F(one(quality,kind="arm",stratum="all",arm_a=a)[field]) for a in combo)
        vals = [mean_field(v) for v in permutations(assign)]
        assert len(set(vals)) == 1
        quality_check[field] = float(vals[0])
    # Cyclic permutations are the two extreme allocations at a common diagonal q
    # and balanced anticipated frequencies (each actual route has weight 1/3).
    fwd, rev = assign[1:]+assign[:1], assign[-1:]+assign[:-1]
    ab = [hits(x)-default for x in (fwd,rev)]
    # Verify independently by enumerating all wrong labels, with/without equal shares.
    wrong = [(h,hits(h)-default) for h in product(assign,repeat=3)
             if all(a!=b for a,b in zip(h,assign))]
    assert sorted(x for h,x in wrong if len(set(h))==3) == sorted(ab)
    assert len(wrong) == 8 and max(x for h,x in wrong)<0
    def scenario(w):
        def gain(q):
            return (q*net+(1-q)*w)/den
        q0 = F(-w,net-w)
        assert gain(q0) == 0
        return dict(all_wrong_delta=float(w),gain80_pp=pp(gain(F(4,5))),zero_pct=pp(q0))
    scenarios = {label(fwd):scenario(ab[0]),label(rev):scenario(ab[1]),
                 "symmetric":scenario(F(sum(ab),2)),
                 "free_shares_worst":scenario(min(x for h,x in wrong)),
                 "free_shares_best":scenario(max(x for h,x in wrong))}
    check(F(-sum(ab),2*net-sum(ab)),one(op,kind="linear_break_even")["q"])
    for v in op:
        if v["kind"]=="sensitivity":
            q=float(v["q"])
            check((q*net+(1-q)*sum(ab)/2)/den,v["gain"])
    assert net%3==0
    per = net//3
    bykey = [per//3+int(i<per%3) for i in range(3)]
    assert sum(bykey)==per
    assert all(min(panels[k]["lower_counts_forward_losses"])>=t for k,t in zip(keys,bykey))
    assert hits(assign)-3*per==default
    worst = dict(errors_per_route=per,errors_per_route_by_key=bykey,
                 zero_pct=pp(1-F(per,n)),assumption="Outcome-dependent errors, empirical. Equal counts, not equal clean quality.")
    # Expected added successes expressed in units of the 3*n balanced sample.
    delta = {a:[p[a,c]-p[fixed,c] for c in routes] for a in assign}
    resources = []
    for alt in [(fixed,)*3,(fixed,"G0",fixed),(fixed,fixed,"H1"),assign,("H1","H0","H1"),(fixed,"H0",fixed)]:
        fits = [one(cost,kind="fit",key=k,arm=a) for k in keys for a in sorted(set(alt))]
        time = sum(float(x["elapsed_components_standalone_s"]) for x in fits)
        if "G0" in alt and "G1" in alt:
            time -= sum(float(x["teacher_standalone_s"]) for x in fits if x["arm"]=="G0")
        size = sum(int(x["decoder_tensor_bytes"]) for x in fits)/2**30
        resources.append(dict(choices=label(alt),fits=len(fits),hits=hits(alt),
                    rate_pct=pp(F(hits(alt),den)),seconds=time,GiB=size))
    for nm,idx in (("constant_G1",0),("route_policy",3)):
        check(resources[idx]["seconds"],sum(float(one(cost,kind="group",key=k,arm=nm)
              ["elapsed_components_shared_s"]) for k in keys))
    check(resources[1]["seconds"]+resources[2]["seconds"]-resources[0]["seconds"],resources[3]["seconds"])
    assert resources[1]["hits"]+resources[2]["hits"]-default==hits(assign)
    desc = {}
    for a in ("G0","H1"):
        var = 0
        for k in keys:
            b = panels[k]["branch"][a]
            m = panels[k]["n"]
            var += (b["won"]+b["lost"]-b["net"]**2/m)/(m*(m-1))
        z = branch[a]["net"]/den
        # t(.975,1613) from scipy.stats.t, unadjusted and descriptive only.
        half = 1.961435789907183*sqrt(var)/9
        desc[a] = [pp(x) for x in (z,z-half,z+half)]
    for x,y in zip(desc["H1"],json.loads((base/"derived.json").read_text("utf-8-sig"))["posthoc_three_minus_two_pp"]):
        assert abs(x-y)<1e-8
    # Each source's diagonal minus its 3 by 3 mean is in [-2/3,2/3].
    b = (4/3)*sqrt(log(2/0.05)/(2*n))
    descriptive = dict(branch_pp_unadjusted95=desc, matching_hoeffding_unadjusted95_pp=[
                       pp(match/den-b),pp(match/den+b)])
    bridge = [p["H0","resize"]-p["H1","resize"],p["G0","resize"]-p["H0","resize"],
              p["H1","resize"]-p["G1","resize"],p["H1","combined"]-p["G1","combined"]]
    assert sum(bridge[:3]) == branch["G0"]["net"] and sum(bridge)==net
    assert bridge[0] == pairs["H0","H1","resize"]-pairs["H1","H0","resize"]
    assert bridge[2] == pairs["H1","G1","resize"]-pairs["G1","H1","resize"]
    assert resources[4]["hits"]-hits(("H1",)*3)==bridge[0]
    ablate = dict(bridge_counts=bridge,delta_H0_minus_G0_resize=p["H0","resize"]-p["G0","resize"],
                  H0_only=pairs["H0","G0","resize"],G0_only=pairs["G0","H0","resize"])
    for name in ("clean_rate","psnr_db","lpips"):
        def qval(a):return F(one(quality,kind="arm",stratum="all",arm_a=a)[name])
        ablate["abs_H0_G1_"+name]=float(abs(qval("H0")-qval("G1")))
    assert resources[5]["hits"]-resources[1]["hits"] == ablate["H0_only"]-ablate["G0_only"]
    out = dict(guidance=ablate,descriptive=descriptive,scope="Descriptive reanalysis. The inferential decisions are unchanged.",
        order=routes, registered=assign, reference=fixed, by_key=panels, delta_from_G1=delta,
        fh1=dict(swap_pp=pp((j-r)/2), matching_pp=pp((j-r)/4),
           projected_pp=[float(projection[s])/4 for s in ("lower_pp","upper_pp")],
           versus_H1_pp=pp(-r/2)),
        clean_means_each_permutation=quality_check,
        independent_error_scenarios=scenarios, dependent_witness=worst,
        branch_costs=resources, development_gain_pp=dev["gain_by_route_pp"])
print(json.dumps(out,indent=2,allow_nan=False))
