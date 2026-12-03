"""Render public, reproducible README figures. Run from the repository root."""
import csv,json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ASSETS=ROOT/"assets"
TRACE=ROOT/"research/verification-replay/trace_rest"
bg="#0c1122"; ink="#e9edff"; mute="#a6b1d0"; purple="#a58aff"; cyan="#58dfd2"; gold="#ffc478"
plt.rcParams.update({"figure.facecolor":bg,"axes.facecolor":bg,"axes.edgecolor":"#46506c","axes.labelcolor":mute,"xtick.color":mute,"ytick.color":mute,"text.color":ink,"font.size":11,"savefig.facecolor":bg,"axes.titleweight":"bold"})
labels={x["oid"]:x for x in json.loads((TRACE/"labels.json").read_text())}
points=defaultdict(list)
with (TRACE/"observations.csv").open(newline="") as f:
 for r in csv.DictReader(f):
  if r["oid"] in labels and r["isdiffpos"] in ("1","t","True"):
   try:
    m,t,e=float(r["magpsf"]),float(r["mjd"]),float(r["sigmapsf"])
    if np.isfinite([m,t,e]).all() and e>=0: points[r["oid"]].append((t,m,e,r["fid"]))
   except ValueError: pass
eligible=[k for k in points if len(points[k])>=5]
chosen=sorted(eligible,key=lambda k:(-len(points[k]),k))[:3]
fig,axs=plt.subplots(1,len(chosen),figsize=(12.8,4.25),squeeze=False)
fig.text(.045,.92,"Optical transient evidence",fontsize=24,weight="bold")
fig.text(.045,.85,"Public ZTF historical replay  |  Measured difference magnitudes and reported uncertainties",color=mute,fontsize=11)
for ax,k in zip(axs[0],chosen):
 rows=points[k]; t0=min(a[0] for a in rows)
 for band,color,name in [("1",cyan,"g"),("2",purple,"r"),("3",gold,"i")]:
  r=[a for a in rows if a[3]==band]
  if r: ax.errorbar([a[0]-t0 for a in r],[a[1] for a in r],yerr=[a[2] for a in r],fmt="o",ms=4.2,color=color,alpha=.9,capsize=1.6,label=name)
 ax.invert_yaxis(); ax.grid(alpha=.16); ax.set_title(labels[k]["name"]+"  /  "+labels[k]["type"],fontsize=12)
 ax.set_xlabel("Days since first archived point"); ax.legend(loc="best",frameon=False,labelcolor=ink)
axs[0][0].set_ylabel("Difference magnitude")
fig.subplots_adjust(left=.07,right=.97,bottom=.17,top=.73,wspace=.30)
fig.savefig(ASSETS/"readme-ztf-evidence.png",dpi=155);plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12.8,4.4))
fig.text(.045,.92,"Evidence-efficient investigation",fontsize=24,weight="bold")
fig.text(.045,.85,"Selected controlled comparisons  |  See research tables for conditions and limitations",color=mute,fontsize=11)
data=[("Selective repair","Task attempts",[1344,384],["Full re-review","Selective repair"]),("Shared allocation","Terminal outcomes",[24,32],["Independent","Shared budget"]),("Motion recovery","Recovered injections",[5,10,11],["Peak linkage","Linear stack","Quadratic stack"])]
for ax,(title,unit,values,names) in zip(axs,data):
 y=np.arange(len(values)); colors=["#56617e",purple,cyan][-len(values):] if len(values)==3 else ["#56617e",cyan]
 ax.barh(y,values,color=colors,height=.46);ax.set_yticks(y,names);ax.invert_yaxis();ax.set_xlim(0,max(values)*1.23)
 for i,v in enumerate(values): ax.text(v+max(values)*.025,i,str(v),va="center",color=ink,weight="bold")
 ax.set_title(title,loc="left",fontsize=14,pad=16);ax.set_xlabel(unit);ax.grid(axis="x",alpha=.15)
 for side in ("top","right","left"):ax.spines[side].set_visible(False)
fig.subplots_adjust(left=.16,right=.98,bottom=.18,top=.68,wspace=.85)
fig.savefig(ASSETS/"readme-research-results.png",dpi=155);plt.close(fig)
