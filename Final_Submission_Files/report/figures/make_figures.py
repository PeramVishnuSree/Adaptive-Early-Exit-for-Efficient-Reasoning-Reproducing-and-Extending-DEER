import sys, math, json
sys.path.insert(0, sys.argv[1])
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adadeer.replay import load_jsonl, replay, summarize, ReplayConfig
from adadeer.policy import EvidenceDEER, FixedThresholdDEER, normalize_answer
R=sys.argv[1]; T=R+"/results/traj/"; OUT=R+"/report/figures/"
rc=ReplayConfig(10,4800,"logged")
BLUE,ORANGE,AQUA,INK,MUTED="#2a78d6","#eb6834","#1baf7a","#222222","#8a8a85"
plt.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Times","DejaVu Serif"],"mathtext.fontset":"stix",
  "font.size":8,"axes.labelsize":8,"legend.fontsize":7,"xtick.labelsize":7,"ytick.labelsize":7,
  "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#555","axes.linewidth":0.6,
  "grid.color":"#e2e2de","grid.linewidth":0.5,"lines.linewidth":1.6,"pdf.fonttype":42})
class ParseDEER(FixedThresholdDEER):
    def should_exit(self,a,c,r): return normalize_answer(a) is not None and c>self.tau
taus=[.8,.85,.9,.93,.95,.97,.99,.995,.999]; thetas=[2.2,3.0,3.5,4.0,4.6,5.0,5.5,6.0,6.9]
# ---------- Fig: tradeoff (3 panels)
fig,axes=plt.subplots(1,3,figsize=(7.16,2.25))
for ax,(title,f) in zip(axes,[("GSM8K (100)","eval_gsm8k.jsonl"),("MATH-500 (first 100)","eval_math500.jsonl"),("MATH-500 (all 500)","full_math500.jsonl")]):
    P=load_jsonl([T+f])
    def curve(pols): 
        s=[summarize(replay(P,p,rc)) for p in pols]; return [x['tokens'] for x in s],[x['acc'] for x in s]
    x,y=curve([FixedThresholdDEER(t) for t in taus]); ax.plot(x,y,"o--",color=ORANGE,ms=3.5,label=r"DEER ($\tau$ sweep)")
    i=taus.index(.95); ax.annotate(r"$\tau$=0.95",(x[i],y[i]),xytext=(6,-11),textcoords="offset points",fontsize=6.5,color=INK)
    x,y=curve([ParseDEER(t) for t in taus]); ax.plot(x,y,"s:",color=AQUA,ms=3.5,label=r"DEER-P ($\tau$ sweep)")
    x,y=curve([EvidenceDEER(th,1.0) for th in thetas]); ax.plot(x,y,"^-",color=BLUE,ms=4,label=r"AdaDEER ($\theta$ sweep, $\rho$=1)")
    s=summarize(replay(P,EvidenceDEER(4.6,1.0),rc)); ax.plot([s['tokens']],[s['acc']],"*",color=BLUE,ms=10,mec="white",mew=0.6,zorder=5)
    ax.annotate(r"$\theta$=4.6",(s['tokens'],s['acc']),xytext=(4,6),textcoords="offset points",fontsize=6.5,color=BLUE,ha="left")
    from adadeer.experiments import NeverExit
    s=summarize(replay(P,NeverExit(),rc)); ax.plot([s['tokens']],[s['acc']],"D",color=INK,ms=4,label="Full reasoning")
    ax.set_title(title,fontsize=8); ax.set_xlabel("avg. output tokens per problem"); ax.grid(True)
axes[0].set_ylabel("accuracy (%)")
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc="upper center",ncol=4,frameon=False,bbox_to_anchor=(0.5,1.02))
fig.tight_layout(rect=(0,0,1,0.9)); fig.savefig(OUT+"tradeoff.pdf"); fig.savefig(OUT+"tradeoff.png",dpi=200)
# ---------- Fig: example trajectories
P={p.id:p for p in load_jsonl([T+"full_math500.jsonl"])}
sig=lambda z:1/(1+math.exp(-z)); lg=lambda c:math.log(c/(1-c))
fig,axes=plt.subplots(1,2,figsize=(3.5,2.05))
spec=[("math500-181","(a) DEER-0.95 exits too early",{"D.95":1,"D.99":2,"Ada":2}),
      ("math500-341","(b) DEER-0.99 exits too late",{"D.95":1,"D.99":5,"Ada":2})]
for ax,(pid,lab,ex) in zip(axes,spec):
    p=P[pid]; cks=p.checkpoints[:6]; ks=list(range(1,len(cks)+1))
    taus_k=[]; prev=None; E=0
    for c in cks:
        a=normalize_answer(c.answer); cc=min(max(c.confidence,1e-4),1-1e-4); rep=a is not None and a==prev
        taus_k.append(sig(4.6-(E if rep else 0))); E=lg(cc)+(E if rep else 0); prev=a
    ax.axhline(.95,color=ORANGE,ls="--",lw=0.9); ax.axhline(.99,color=ORANGE,ls=":",lw=0.9)
    for k,t in list(zip(ks,taus_k))[:ex['Ada']]:
        if t>=0.93: ax.hlines(t,k-0.3,k+0.3,color=BLUE,lw=2)
        else:
            ax.plot(k,0.9335,"v",color=BLUE,ms=4); ax.text(k,0.9285,f"{t:.2f}",fontsize=5.5,ha="center",va="top",color=BLUE)
    for k,ck in zip(ks,cks):
        ax.plot(k,ck.confidence,"o" if ck.correct else "x",color=INK,ms=4 if ck.correct else 5,mew=1.1,mfc="white")
    # exit labels
    byk={}
    for name,k in ex.items(): byk.setdefault(k,[]).append(name)
    for k,names in byk.items():
        up=cks[k-1].correct
        ax.annotate("\n".join(names),(k,cks[k-1].confidence),xytext=(0,7 if up else -8),textcoords="offset points",ha="center",va="bottom" if up else "top",fontsize=5.5,color=INK)
    ax.set_ylim(0.92,1.022); ax.set_xlim(0.4,len(ks)+0.6); ax.set_xticks(ks); ax.set_xlabel("checkpoint $k$")
    ax.set_title(lab,fontsize=7); ax.grid(True,axis="y")
axes[0].set_ylabel("confidence $c_k$")
from matplotlib.lines import Line2D
hd=[Line2D([],[],marker="o",ls="",mfc="white",color=INK,ms=4,label="correct $\\hat y_k$"),
    Line2D([],[],marker="x",ls="",color=INK,ms=5,label="wrong $\\hat y_k$"),
    Line2D([],[],color=BLUE,lw=2,label="AdaDEER $\\tau_k$"),
    Line2D([],[],color=ORANGE,ls="--",lw=0.9,label="DEER $\\tau$=0.95 / 0.99")]
fig.legend(handles=hd,loc="lower center",ncol=4,frameon=False,fontsize=5.6,handlelength=1.4,columnspacing=0.8,bbox_to_anchor=(0.5,-0.01))
fig.tight_layout(rect=(0,0.07,1,1)); fig.savefig(OUT+"examples.pdf"); fig.savefig(OUT+"examples.png",dpi=220)
for pid in ["math500-181","math500-341"]:
    print(pid,[(c.answer,round(c.confidence,4),c.correct,int(c.reasoning_tokens)) for c in P[pid].checkpoints[:6]])
