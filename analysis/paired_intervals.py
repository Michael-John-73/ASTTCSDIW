"""Recompute paired source-level intervals from anonymous integer moments.
Python 3.10+ and SciPy. Run with assertions enabled. Outputs JSON to stdout.
"""
import csv, json, math
from fractions import Fraction as F
from pathlib import Path
from scipy.stats import t

assert __debug__
root = Path(__file__).resolve().parent
def load(file):
    return json.loads((root / file).read_text(encoding="utf-8-sig"))
def table(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))
def check(x, y, tolerance=1e-9):
    assert abs(float(x) - float(y)) < tolerance, (x, y)

mom = load("paired_moments.json")
cols = mom["components"]
K = mom["strata"]
assert [r["key"] for r in K] == [0, 1, 2]
assert all(r["n"] == 1614 for r in K)
assert len(set(cols)) == len(cols) == 12
for b in K:
    X = b["cross_products"]
    assert len(X) == len(b["sums"]) == len(cols)
    assert all(len(row) == len(cols) for row in X)
    assert all(X[i][j] == X[j][i] for i in range(len(cols)) for j in range(len(cols)))
    assert all(b["n"] * X[i][i] >= b["sums"][i]**2 for i in range(len(cols)))

# Numerators are integer weights in the component order. A single divisor
# converts each source's contrast to a rate on the three-route scale.
contrasts = {
    "J": (1, dict(J=1)), "R": (1, dict(R=1)),
    "V": (3, dict(G0r=1,H1d=1)),
    "W": (3, dict(W3=1)), "T": (3, dict(T3=1)),
    "forward": (15, dict(G0r=4,H1d=4,G0j=1,H1r=1)),
    "reverse": (15, dict(G0r=4,H1d=4,H1j=1,G0d=1)),
    "reverse_minus_forward": (15, dict(H1j=1,G0d=1,G0j=-1,H1r=-1)),
    "symmetric": (30, dict(G0r=8,H1d=8,G0j=1,H1r=1,H1j=1,G0d=1)),
    "free_min": (15, dict(G0r=4,H1d=4,G0j=1,H1r=1,G0d=1)),
    "free_max": (15, dict(G0r=4,H1d=4,H1j=1)),
    "detect": (3, dict(det3=1)),
    "G0_only": (3, dict(G0r=1)), "H1_only": (3, dict(H1d=1)),
    "H0_minus_G0": (3, dict(H0r=1,G0r=-1)),
    "forward_G0": (15, dict(G0r=4,G0j=1)),
    "reverse_G0": (15, dict(G0r=4,G0d=1)),
    "forward_H1": (15, dict(H1d=4,H1r=1)),
    "reverse_H1": (15, dict(H1d=4,H1j=1)),
    "matching": (9, dict(G0r=2,H1d=2,G0j=-1,G0d=-1,H1j=-1,H1r=-1)),
    "mix": (9, dict(G0j=1,G0r=1,G0d=1,H1j=1,H1r=1,H1d=1))
}
# Two reduced policies sharing the same default, training library and route labels.
# Scores are source averages, with all signs in the order resize minus combined.
contrasts.update({
    "resize_minus_combined_exact": (3,dict(G0r=1,H1d=-1)),
    "resize_minus_combined_forward": (15,dict(G0r=4,G0j=1,H1d=-4,H1r=-1)),
    "resize_minus_combined_reverse": (15,dict(G0r=4,G0d=1,H1d=-4,H1j=-1)),
})
primary = {"J","R","V","W","T"}
triple = {"forward","reverse","reverse_minus_forward"}
def moments(row, divisor, coeff):
    assert set(coeff).issubset(cols)
    v = [coeff.get(x,0) for x in cols]
    n, g = row["n"], row["cross_products"]
    s = sum(i*j for i,j in zip(v,row["sums"]))
    ss = sum(v[i]*g[i][j]*v[j] for i in range(len(v)) for j in range(len(v)))
    mean = F(s,n*divisor)
    varmean = F(n*ss-s*s,n*n*(n-1)*divisor**2)
    assert varmean >= 0
    return mean, varmean

def estimate(name, indices):
    terms = [moments(K[i], *contrasts[name]) for i in indices]
    m = len(terms)
    mean = 100*float(sum(x for x,_ in terms)/m)
    se = 100*math.sqrt(float(sum(y for _,y in terms)))/m
    def interval(tail):
        half = float(t.isf(tail, 1613))*se
        return [mean-half,mean+half]
    x = dict(mean_pp=mean,se_pp=se,nominal_95_pp=interval(.025))
    if m==3 and name in primary:
        x["registered_99_5_pp"]=interval(.0025)
    if m==3 and name in triple:
        x["three_contrast_bonferroni_pp"]=interval(.025/3)
    return x

results = {name:{k:estimate(name,kids) for k,kids in
                [("all",[0,1,2]),("0",[0]),("1",[1]),("2",[2])]} for name in contrasts}
for key in ("all","0","1","2"):
    def point(s): return results[s][key]["mean_pp"]
    check(point("reverse")-point("forward"),point("reverse_minus_forward"))
    check((point("reverse")+point("forward"))/2,point("symmetric"))
    check(point("matching")+point("mix"),point("V"))
    for d in ("forward","reverse"):
        check(point(d+"_G0")+point(d+"_H1"),point(d))
    check(point("V"),point("G0_only")+point("H1_only"))
for row in table("effects.csv"):
    if row["effect"] in primary:
        rec = results[row["effect"]]["all"]
        check(rec["mean_pp"],row["estimate_pp"])
        check(rec["se_pp"],100*float(row["se"]))
        for x,field in zip(rec["registered_99_5_pp"],["lower_pp","upper_pp"]):
            check(x,row[field])
dev = table("development_candidates.csv")
assert len(dev)==6 and all(int(v["n"])==100 and int(v["clean"])>=90
       and float(v["psnr_db"])>=30 and float(v["lpips"])<=.10 for v in dev)
order = ("jpeg","resize","combined")
design = load("design.json")
choice = {}
for item,items in [("default",order)]+[(x,[x]) for x in order]:
    s = sorted([(sum(int(v[i]) for i in items),v["arm"]) for v in dev],reverse=True)
    assert s[0][1]==(design["constant"] if item=="default" else design["policy"][item])
    assert s[0][0]>s[1][0]
    choice[item] = dict(winner=s[0][1],successes=s[0][0],runner_up=s[1][1],runner_up_successes=s[1][0])
byarm = {(r["arm_a"],r["condition"]):r for r in table("counts.csv")
         if r["stratum"]=="all" and r["kind"]=="positive"}
counts = {field:[sum(int(byarm[a,c][field]) for a,c in zip(seq,order)) for seq in
          [[design["constant"]]*3,[design["policy"][c] for c in order]]]
          for field in ("recovered","detected","misattributed")}
for label,field in [("V","recovered"),("detect","detected")]:
    a,b=counts[field]
    check(100*(b-a)/14526,results[label]["all"]["mean_pp"])
# Table 8. Expected routing is conditioned on the actual route.
# Compute all three rows from the measured recovery counts, independent of the
# moment coefficients above. The same forecast is sent to both reduced policies.
M = sum(int(byarm["G1", c]["n"]) for c in order)
assert M == 14526
policy_r = ("G1", "G0", "G1")
policy_d = ("G1", "G1", "H1")
def reduction(policy, accuracy, shift):
    x = F(0)
    for k, c in enumerate(order):
        def rec(a):
            return int(byarm[a,c]["recovered"])
        x += (accuracy*rec(policy[k])+(1-accuracy)*rec(policy[(k+shift)%3])-rec("G1"))
    return x
budget = {}
for kind,accuracy,shift,lhs,rhs in [
    ("exact",F(1),0,"G0_only","H1_only"),
    ("forward",F(4,5),1,"forward_G0","forward_H1"),
    ("reverse",F(4,5),-1,"reverse_G0","reverse_H1")]:
    name="resize_minus_combined_"+kind
    r,d=(reduction(policy,accuracy,shift) for policy in (policy_r,policy_d))
    check(results[lhs]["all"]["mean_pp"],100*r/M)
    check(results[rhs]["all"]["mean_pp"],100*d/M)
    check(results[name]["all"]["mean_pp"],100*(r-d)/M)
    for label in ["all","0","1","2"]:
        check(results[name][label]["mean_pp"],
              results[lhs][label]["mean_pp"]-results[rhs][label]["mean_pp"])
    budget[kind]=(r,d)
def mix_line(idx):
    start=budget["reverse"][idx]
    return (start,budget["forward"][idx]-start)
def combine(v,w,op):
    return tuple(a+op*b for a,b in zip(v,w))
g,h=mix_line(0),mix_line(1)
lines={"resize":g, "combined":h, "direct":combine(g,h,-1), "full":combine(g,h,1)}
def describe_line(a,b):
    root=-a/b if b else None
    valid=root is not None and 0<=root<=1
    if valid:
        assert a+b*root==0
    return dict(intercept=float(a),slope=float(b),
                zero_lambda=float(root) if valid else None,
                zero_exact=str(root) if valid else None)
thresholds={k:describe_line(*v) for k,v in lines.items()}
qual={x["arm_a"]:x for x in table("quality.csv") if x["stratum"]=="all" and x["kind"]=="arm"}
def quality_mean(policy,field):
    return sum(F(qual[a][field]) for a in policy)/3
qualities={field:float(quality_mean(policy_r,field)-quality_mean(policy_d,field))
           for field in ["clean_rate","psnr_db","lpips"]}
fits=[x for x in table("costs.csv") if x["kind"]=="fit"]
def cost(policy):
    subset=[x for x in fits if x["arm"] in policy]
    assert len(subset)==6
    seconds=sum(F(x[k]) for x in subset for k in ["setup_s","update_s","save_s"])
    seconds+=sum(max(F(x["teacher_standalone_s"]) for x in subset if x["key"]==key)
                 for key in ["0","1","2"])
    return seconds,sum(int(x["decoder_tensor_bytes"]) for x in subset)
rt,rb=cost(policy_r)
dt,db=cost(policy_d)
assert rb==db
direct_table=dict(order="resize switch minus combined switch",M=M,
    policies=[policy_r,policy_d],tensor_bytes_each=rb,
    GiB_each=rb/(2**30),fit_seconds_difference=float(rt-dt),
    pre_transform_mean_differences=qualities,
    expected_net_counts={k:dict(resize=float(v),combined=float(w),difference=float(v-w))
                         for k,(v,w) in budget.items()},
    lambda_lines_expected_counts_at_q80=thresholds,
    interpretation="Exploratory conditional contrasts. Lambda is the forward share of errors. Null roots refer to fitted mean counts, not population limits.")
print(json.dumps(dict(table9=direct_table, q=.8, df=1613, development=choice,
      totals_default_then_policy=counts, coefficients=contrasts,results=results,
      note="Primary inferences retain their original intervals. All error scenarios use fixed probabilities. Bounds for free shares condition on the observed extreme assignments. Only the three stated pooled contrasts receive the separate exploratory adjustment."),
      indent=2,allow_nan=False))
