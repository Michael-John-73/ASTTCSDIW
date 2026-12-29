"""Reproduce Figure 4 from paired recovery counts in the supplemental ledgers."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
here=Path(__file__).resolve().parent
def load(name):
    with (here/'repeat'/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
d={(int(r['s']),r['effect']):r for r in load('policy_pairs.csv') if r['stratum']=='all' and r['condition']=='pooled'}
e={(int(r['s']),r['effect']):r for r in load('effects.csv')}
teal,clay,ink,grid='#00766d','#ad4728','#19364f','#dbe3e8'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'pdf.fonttype':42,'ps.fonttype':42})
fig=plt.figure(figsize=(7.18,2.08))
for j,(code,title) in enumerate([('V','(a)   Original rule vs G1'),('reselected_vs_original','(b)   Reselected vs original rule')]):
    ax=fig.add_axes([.052+.505*j,.238,.415,.535])
    ax.set_title(title,loc='left',fontsize=9.3,pad=9,color=ink)
    ax.set_yticks([2,1,0],['S0','S1','S2'])
    ax.tick_params(axis='both',length=0,pad=4)
    ax.set_xlim(-350,715);ax.set_ylim(-.52,2.52)
    ax.set_xticks([-200,0,200,400,600],['200','0','200','400','600'])
    ax.set_axisbelow(True);ax.grid(axis='x',linewidth=.55,color=grid)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.axvline(0,color=ink,lw=.9)
    for s in range(3):
        r=d[s,code];win,loss=int(r['n10']),int(r['n01'])
        assert win-loss==int(e[s,code]['net'])==int(r['delta_n']) and int(r['n'])==14526
        ax.barh(2-s,-loss,.52,color=clay)
        ax.barh(2-s,win,.52,color=teal)
        ax.text(-loss-19,2-s,str(loss),ha='right',va='center',color=clay,fontsize=8.2)
        ax.text(win+19,2-s,str(win),ha='left',va='center',color=teal,fontsize=8.2)
    ax.set_xlabel('Source–route pairs changing outcome',labelpad=4)
fig.legend(handles=[Patch(color=clay,label='Lost exact recovery'),Patch(color=teal,label='Gained exact recovery')],
           loc='upper center',bbox_to_anchor=(.5,1.019),ncol=2,frameon=False,fontsize=8,handlelength=1.4,columnspacing=2.2)
(here/'figures').mkdir(exist_ok=True)
fig.savefig(here/'figures/repeat.pdf',metadata={'CreationDate':None,'ModDate':None})
plt.close(fig)