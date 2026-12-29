"""Audit the aggregate data behind the paper and rebuild the two figures.
Use Python 3.10+ with numpy, scipy and matplotlib. No model or network access.
Run 'python reproduce.py' next to the CSV files in this folder.
"""
import csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.stats import beta, t
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

base = Path(__file__).resolve().parent
figs = base / "figures"
figs.mkdir(exist_ok=True)
def rows(stem):
    with (base/(stem+'.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def near(x,y):
    assert abs(float(x)-float(y)) < 1e-9, (x,y)
n = 4842
conditions = ['clean','jpeg','resize','combined']
route = conditions[1:]
arms = ['U0','H0','G0','H1','G1']
C = rows('counts')
Z = {(r['arm_a'],r['condition']):int(r['recovered']) for r in C
     if r['kind']=='positive' and r['stratum']=='all'}
D = {(r['arm_a'],r['condition']):int(r['detected']) for r in C
     if r['kind']=='positive' and r['stratum']=='all'}
P = {(r['arm_a'],r['arm_b'],r['condition'],r['stratum']):r for r in C if r['kind']=='pair'}
E = {r['effect']:r for r in rows('effects')}
Q = rows('quality')
assert len(C)==168 and len(P)==80 and len(Z)==20
for (a,b,c,k),r in P.items():
    both,win,loss,neither = [int(r[x]) for x in ('n11','n10','n01','n00')]
    assert both+win+loss+neither==int(r['n']) and win-loss==int(r['delta_n'])
    if k=='all':
        assert Z[a,c]==both+win and Z[b,c]==both+loss
        for tag in ('n10','n01','n11','n00'):
            assert int(r[tag])==sum(int(P[a,b,c,str(k)][tag]) for k in range(3))
for r in rows('fpr'):
    v,N = int(r['detection_false_positives']),int(r['n'])
    near(beta.ppf(1-.025/8,v+1,N-v),r['cp_upper'])
    assert float(r['cp_upper'])<=.01
for r in Q:
    if r['stratum']!='all': continue
    if r['kind']=='arm':
        assert float(r['psnr_db'])>=30 and float(r['lpips'])<=.1 and float(r['clean_rate'])>=.9
        near(float(r['clean_rate']),Z[r['arm_a'],'clean']/n)
    else:
        assert abs(float(r['delta_clean_pp']))<=2 and abs(float(r['delta_psnr_db']))<=1 and abs(float(r['delta_lpips']))<=.01
for k in 'JRVWT':
    r=E[k]
    mean=np.mean([float(r['mean_key'+str(i)]) for i in range(3)])
    se=(sum(float(r['variance_key'+str(i)]) for i in range(3))/(9*1614))**.5
    near(mean,r['estimate'])
    for sign,field in ((1,'upper'),(-1,'lower')):
        near(mean+sign*t.ppf(1-.025/10,1613)*se,r[field])
def perf(rule):return sum(Z[a,c] for a,c in zip(rule,route))/(n*3)
baseline = ('G1',)*3
full = ('G1','G0','H1')
small = ('G1','G0','G1')
upper = tuple(max(arms,key=lambda a:Z[a,c]) for c in route)
for tag,value in [('J',(Z['H1','jpeg']-Z['H0','jpeg'])/n),
                  ('R',(Z['H1','resize']-Z['H0','resize'])/n),
                  ('V',perf(full)-perf(baseline)),('W',perf(('H0',)*3)-perf(('U0',)*3)),
                  ('T',perf(('G0',)*3)-perf(('H0',)*3))]:
    near(value,E[tag]['estimate'])
def scenario(q):
    return sum((q if i==j else (1-q)/2)*(Z[a,c]-Z['G1',c]) for i,a in enumerate(full)
               for j,c in enumerate(route))*100/(3*n)
slope = scenario(1)-scenario(0)
q0 = -scenario(0)/slope
for r in rows('policies'):
    if r['kind'] in ('sensitivity','primary'):near(scenario(float(r['q'])),r['gain_pp'])
    if r['kind']=='linear_break_even':near(q0,r['q'])
COST = rows('costs')
def cost(rule):
    data=[r for r in COST if r['kind']=='fit' and r['arm'] in rule]
    assert len(data)==3*len(set(rule))
    s=sum(float(r['elapsed_components_standalone_s']) for r in data)
    if {'G0','G1'}<=set(rule):
        s-=sum(float(r['teacher_standalone_s']) for r in data if r['arm']=='G0')
    return s,sum(int(r['decoder_tensor_bytes']) for r in data)/2**30
for model,label in ((baseline,'constant_G1'),(full,'route_policy')):
    near(cost(model)[0],sum(float(r['elapsed_components_shared_s']) for r in COST if r['kind']=='group' and r['arm']==label))
dlist=[];var=0
for j in range(3):
    r=P['H1','G1','combined',str(j)]
    wins,losses,m=int(r['n10']),int(r['n01']),int(r['n'])
    d=(wins-losses)/m
    dlist.append(d)
    var+=(wins+losses-m*d*d)/(m*(m-1))
delta=100*sum(dlist)/9
err=100*t.ppf(.975,1613)*var**.5/9
near(delta,100*(perf(full)-perf(small)))

with (base/'design.json').open(encoding='utf-8') as f:
    spec=json.load(f)
with (base/'development.json').open(encoding='utf-8') as f:
    dev=json.load(f)
assert spec['arms']==arms and spec['conditions']==conditions
assert tuple(spec['policy'][c] for c in route)==full
assert spec['constant']==baseline[0] and dev['policy']==spec['policy']
assert dev['constant']==spec['constant'] and dev['development_only']
dev_y={}
for row in rows('dev_contrasts'):
    both,win,loss,neither=[int(row[tag]) for tag in ('n11','n10','n01','n00')]
    assert both+win+loss+neither==100
    for tag,suc in [('after',both+win),('before',both+loss)]:
        assert dev_y.setdefault((row[tag],row['condition']),suc)==suc
for a in dev['ranking']:
    near(sum(dev_y[a,c] for c in route)/3,dev['average_pp'][a])
assert all(dev_y[a,c]==max(dev_y[b,c] for b in dev['ranking']) for a,c in zip(full,route))
near(sum(dev_y[a,c] for a,c in zip(full,route))/3,dev['selected_pp'])
near(sum(dev_y[a,c] for a,c in zip(baseline,route))/3,dev['fixed_pp'])
negative={(r['domain'],r['condition']):r for r in C if r['kind']=='negative'}
assert len(negative)==8 and len(rows('fpr'))==8
for r in rows('fpr'):
    obs=negative[r['domain'],r['condition']]
    assert r['n']==obs['n'] and r['detection_false_positives']==obs['detected']
assert sum(int(r['false_accepted']) for r in negative.values())==0
assert sum(int(r['misattributed']) for r in C if r['kind']=='positive' and r['stratum']=='all')==0
for a in arms:
    for c in conditions:
        pos=[r for r in C if r['kind']=='positive' and r['arm_a']==a and r['condition']==c and r['stratum']!='all']
        assert len(pos)==3 and all(int(r['n'])==1614 for r in pos)
        assert sum(int(r['recovered']) for r in pos)==Z[a,c]
        assert sum(int(r['detected']) for r in pos)==D[a,c]
for k in 'JRVWT':
    h=(2/3 if k=='V' else 1)*np.sqrt(2*np.log(400)/n)
    near(h,E[k]['hoeffding_half'])
    for j in range(3):
        terms=next(i['terms'] for i in spec['intervals'] if i['name']==k)
        s=sum(int(P[a,b,c,str(j)]['delta_n'])*coef for a,b,c,coef in terms)
        near(s/1614,E[k]['mean_key'+str(j)])
near(float(E['J']['lower'])-float(E['R']['upper']),E['J-R']['lower'])
near(float(E['J']['upper'])-float(E['R']['lower']),E['J-R']['upper'])
assert len([i for i in COST if i['kind']=='fit' and int(i['updates'])==50])==15
assert all(int(r['n'])==n for r in Q if r['stratum']=='all')

result={'successes':{'/'.join(r):[Z[a,c] for a,c in zip(r,route)] for r in (baseline,small,full,upper)},
        'scenario_break_even':q0,'slope_pp':slope,'intercept_pp':scenario(0),
        'posthoc_three_minus_two_pp':[delta,delta-err,delta+err],
        'posthoc_two_fraction_of_gain':(perf(small)-perf(baseline))/(perf(full)-perf(baseline)),
        'posthoc_reduction_fraction':1-cost(small)[0]/cost(full)[0],
        'total_fit_seconds_and_decoder_GiB':{'/'.join(r):cost(r) for r in (baseline,small,full)},
        'aggregates_checked':True}
print(json.dumps(result,indent=2))

mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'text.color':'#142d40',
                     'axes.labelcolor':'#22364a','xtick.color':'#334c5e','ytick.color':'#22364a',
                     'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,
                     'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlepad':10})
teal,clay,ink,grid='#00766d','#ad4728','#19364f','#dde5e9'
def save(fig,stem):
    fig.savefig(figs/(stem+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def simple(ax):
    ax.tick_params(length=0,pad=4)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color=grid,lw=.6)
def panel(ax,tag,title):
    ax.set_title(tag+'   '+title,loc='left',fontsize=9.2,color=ink)
def pp(x):return f'{x:+.2f}'.replace('-','\N{MINUS SIGN}')

fig=plt.figure(figsize=(7.18,2.83))
left=fig.add_axes([.129,.21,.305,.607])
right=fig.add_axes([.60,.21,.35,.607])
panel(left,'a','Exact recovery')
panel(right,'b','Outcomes that changed')
labels=['Unaltered','JPEG','Resized','Both']
ys=np.arange(3,-1,-1)
for y,c in zip(ys,conditions):
    a,b=[100*Z[v,c]/n for v in ['H0','H1']]
    left.plot([a,b],[y,y],lw=2.7,color='#9bb1bc',zorder=2)
    left.scatter(a,y+.065,s=24,c=ink,marker='o',zorder=4)
    left.scatter(b,y-.065,s=34,c=teal,marker='D',zorder=3)
    r=P['H1','H0',c,'all'];w=int(r['n10']);l=int(r['n01'])
    right.barh(y,w,.42,color=teal)
    right.barh(y,-l,.42,color=clay)
    right.text(-l-30,y,str(l),fontsize=7.5,ha='right',va='center',color=clay)
    right.text(w+30,y,f'{w:,}',fontsize=7.5,va='center',color=teal)
left.set_yticks(ys,labels);right.set_yticks(ys,labels)
left.set_xlim(-1,101);left.set_xticks([0,25,50,75,100])
left.set_xlabel('Complete 32-bit IDs (%)',labelpad=5)
right.set_xlim(-710,1680);right.set_xticks([-500,0,500,1000,1500],['500','0','500','1,000','1,500'])
right.set_xlabel('Sources with a discordant result',labelpad=5)
for a in [left,right]:a.set_ylim(-.44,3.47);simple(a)
right.axvline(0,color=ink,lw=.7)
fig.legend(handles=[Line2D([],[],color=ink,marker='o',ls='',label='H0',ms=5),
                    Line2D([],[],color=teal,marker='D',ls='',label='H1',ms=5)],
           loc='upper left',bbox_to_anchor=(.117,1.005),ncol=2,frameon=False,handletextpad=.2,columnspacing=1.1)
fig.legend(handles=[mpl.patches.Patch(color=clay,label='H0 only'),mpl.patches.Patch(color=teal,label='H1 only')],
           loc='upper left',bbox_to_anchor=(.588,1.005),ncol=2,frameon=False,handlelength=1.2,handletextpad=.5,columnspacing=1.2)
save(fig,'paired')
fig=plt.figure(figsize=(3.49,2.52))
ax=fig.add_axes([.16,.211,.79,.70])
ax.set_xlim(0,100);ax.set_ylim(-8.4,3.25)
ax.set_xticks([0,20,40,60,80,100]);ax.set_yticks([-8,-6,-4,-2,0,2])
ax.set_ylabel('Gain over fixed G1 (pp)',labelpad=3)
ax.set_xlabel('Correct route information (%)',labelpad=5)
ax.tick_params(length=0,pad=4)
ax.grid(axis='y',color=grid,lw=.55)
ax.axhline(0,color=ink,lw=.8)
ax.vlines(q0*100,-8.4,0,linestyle='--',lw=.8,color='#617588')
for q,e,color in [(0,q0,clay),(q0,1,teal)]:
    ax.plot([q*100,e*100],[scenario(q),scenario(e)],color=color,lw=1.9)
for q in [0,.5,q0,1]:
    ax.plot(100*q,scenario(q),'o',ms=4.8,color=ink,markeredgecolor='white',markeredgewidth=.65,clip_on=False)
ax.text(8,-8.26,pp(scenario(0)),va='bottom',color=clay,fontsize=7.6)
ax.text(96,2.35,pp(scenario(1)),color=teal,ha='right',va='bottom',fontsize=7.6)
ax.text(74,-5.65,'Break-even\n'+f'{q0*100:.2f}%',color=ink,ha='right',fontsize=7.7)
ax.text(4,1.16,'Gain',color=teal,weight='bold',fontsize=7.6)
ax.text(4,-1.36,'Loss',color=clay,weight='bold',fontsize=7.6)
save(fig,'route')
