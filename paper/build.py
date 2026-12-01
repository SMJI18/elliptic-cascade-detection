"""Generate all empirical content in the manuscript from repository result files."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RESULTS=HERE.parent/"results"
THREE=RESULTS/"phase3/tables"
FOUR=RESULTS/"phase4"
GEN=HERE/"generated"
FIG=HERE/"figures"
COLORS=["#0072B2","#D55E00","#009E73","#7851A9","#A16B00","#333333"]
NAMES={"forest":"Forest","boosting":"Boosting","full":"MC-NGODE","phase2_logistic":"Logistic",
       "evolvegcn":"EvolveGCN-H","roland":"ROLAND-GRU"}
plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"axes.labelsize":9,"legend.fontsize":8})
GEN.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)


def table(name, caption, headers, rows):
    body=[r"\begin{table}[htbp]\centering\small",r"\caption{"+caption+"}",
          r"\label{tab:"+name+"}",r"\begin{tabular}{l"+"r"*(len(headers)-1)+"}",
          r"\toprule", " & ".join(headers)+r" \\",r"\midrule"]
    for row in rows:
        body.append(" & ".join(str(cell) for cell in row)+r" \\")
    body.extend([r"\bottomrule\end{tabular}\end{table}"])
    (GEN/f"{name}.tex").write_text("\n".join(body)+"\n")


def save(fig,name):
    fig.savefig(FIG/f"{name}.pdf",bbox_inches="tight",pad_inches=.04)
    plt.close(fig)


def fixed():
    manifest=json.loads((FOUR/"predictions/manifest.json").read_text())
    history=json.loads((THREE/"bootstrap.json").read_text())
    last=pd.read_csv(RESULTS/"phase3/adapt/hybrid_score_7.csv.gz",usecols=["train_end"]).train_end.max()
    start,end=manifest["steps"][0],manifest["steps"][-1]
    macros=dict(TrainSteps=f"1 to {last}",ValSteps=f"{last+1} to {start-1}",
                TestSteps=f"{start} to {end}",ShiftStep=history["regimes"][1][0],
                SeedCount=len(manifest["seeds"]),DelayGrid=", ".join(map(str,manifest["delays"])),
                WindowGrid=", ".join(map(str,manifest["windows"]))+" and expanding")
    (GEN/"protocol.tex").write_text("".join("\\newcommand{\\"+k+"}{"+str(v)+"}\n" for k,v in macros.items()))
    metrics=pd.read_csv(THREE/"model_metrics.csv")
    dynamic=pd.read_csv(FOUR/"dynamic/metrics.csv")
    metrics=pd.concat([metrics,dynamic],ignore_index=True)
    groups=metrics.groupby(["model","period"])
    averages=groups.mean(numeric_only=True)
    deviations=groups.std(numeric_only=True, ddof=1)
    rows=[]
    for key,title in NAMES.items():
        values=[]
        for period,metric in (("all","ap"),("all","snapshot_ap"),("43_49","ap"),("all","brier")):
            mean=averages.loc[(key,period),metric]
            sd=deviations.loc[(key,period),metric]
            values.append(f"{mean:.3f} ({sd:.3f})")
        rows.append([title,*values])
    late=averages.loc[("forest","43_49")]
    table("main_results",f"Mean (sample standard deviation across fitting seeds). "
          f"In the late period, {late.positives:.0f} of {late.labeled:,.0f} known labels "
          f"were illicit ({late.prevalence*100:.2f}\\%). Brier scores cover the full test period.",
          ["Model","Pooled AP","Snapshot AP","Late pooled AP","Brier"],rows)
    c=pd.read_csv(THREE/"paired_intervals.csv").query("period=='all'").set_index(["left","right"])
    rows=[]
    for l,r,title in [("full","neural_no_graph","Graph versus no messages"),
        ("full","neural_shuffle_snapshot_degree","Graph versus degree shuffle"),
        ("forest_true","forest","Forest with upstream features versus local"),
        ("forest_true","forest_shuffle_snapshot_degree","Forest true versus degree shuffle"),
        ("hybrid_score","hybrid_score_local_control","Hybrid versus matched local forest"),
        ("full","no_attention","Solver attention versus final state"),
        ("stochastic","euler","Stochastic versus deterministic Euler"),
        ("full","no_hawkes","Excitation versus none"),("full","no_macro","Activity context versus none")]:
        a=c.loc[l,r]
        rows.append([title,f"{a.delta_pooled_ap:+.5f}",f"[{a.pooled_lower:+.5f}, {a.pooled_upper:+.5f}]",f"{a.delta_snapshot_ap:+.5f}"])
    table("controls","Matched controls. Differences subtract the second model from the first. Intervals condition on fitted seeds.",
          ["Comparison","Pooled delta","Interval","Snapshot delta"],rows)
    t=pd.read_csv(THREE/"per_step_mean_ap.csv")
    dynamic_steps=pd.read_csv(FOUR/"dynamic/per_step.csv").pivot_table(index="step",columns="model",values="ap")
    t=t.join(dynamic_steps,on="step")
    fig,(ax,b)=plt.subplots(2,1,figsize=(6.4,2.45),sharex=True,gridspec_kw={"height_ratios":[2.7,1]},layout="constrained")
    for (key,title),color,marker in zip(NAMES.items(),COLORS,["o","s","^","D","v","x"]):
        ax.plot(t.step,t[key],label=title,color=color,marker=marker,ms=3,lw=1.3)
    ax.plot(t.step,t.prevalence,color=".35",ls=":",label="Prevalence")
    ax.set_ylabel("Snapshot AP")
    ax.legend(ncol=4,loc="upper center",bbox_to_anchor=(.5,1.55),frameon=False)
    b.bar(t.step,t.positives,color=["#D55E00" if n<10 else "#808080" for n in t.positives])
    scarce=t.loc[t.positives.lt(10)]
    for axis in (ax,b):
        for step in scarce.step:
            axis.axvspan(step-.45,step+.45,facecolor="#FBE8CE",zorder=-2)
    b.scatter(scarce.step, np.full(len(scarce), .84), transform=b.get_xaxis_transform(),
              marker="v", s=24, color="#753A00", clip_on=False)
    b.set(ylabel="Illicit\ncount",xlabel="Elliptic step",xticks=t.step)
    for a in [ax,b]:a.axvline(macros["ShiftStep"]-.5,c="#444444",ls=":",lw=1)
    save(fig,"timeline")
    fig,ax=plt.subplots(figsize=(4.8,2.35),layout="constrained")
    ax.plot([0,1],[0,1],":",color=".35")
    for (key,title),color in zip(NAMES.items(),COLORS):
        files=list((RESULTS/"phase3/neural").glob("full_*.csv.gz")) if key=="full" else (
              list((RESULTS/"phase2").glob("logistic_*.csv.gz")) if key=="phase2_logistic" else
              list((RESULTS/"phase3/baselines").glob(f"{key}_*.csv.gz")))
        if key in {"evolvegcn","roland"}:
            files=list((FOUR/"dynamic").glob(f"{key}_*.csv.gz"))
        all_scores=pd.concat([pd.read_csv(path,usecols=["score","label"]) for path in files])
        known=all_scores.query("label>=0")
        bins=np.minimum((known.score*10).astype(int),9)
        means=known.groupby(bins)[["label","score"]].mean()
        ax.plot(means.score,means.label,marker="o",ms=3,label=title,color=color)
    ax.set(xlabel="Mean predicted probability",ylabel="Observed illicit fraction",xlim=(0,1),ylim=(0,1))
    ax.legend(frameon=False,loc="upper left",bbox_to_anchor=(1,1))
    save(fig,"calibration")


def replay():
    s=pd.read_csv(FOUR/"tables/summary.csv").query("period=='43_49'")
    protocol=json.loads((FOUR/"tables/protocol.json").read_text())
    daily=pd.read_csv(FOUR/"tables/per_step.csv").drop_duplicates("step")
    late=daily[daily.step >= int(s.period.iloc[0].split("_")[0])]
    scarce=late[late.scarce]
    flags=", ".join(f"{int(r.step)} ({int(r.positives)} illicit)" for r in scarce.itertuples())
    (GEN/"uncertainty.tex").write_text(
        f"The uniform-delay replay uses {protocol['draws']:,} paired draws of non-wrapping blocks of "
        f"{protocol['block_length']} snapshots. Intervals cover the central {protocol['interval'].split('%')[0]} percent of bootstrap "
        f"estimates and condition on the fitted seeds. The late period contains "
        f"{int(late.positives.sum())} known illicit transactions. Estimates for steps {flags} "
        "are unreliable. Each block draw reuses the same historical period, so a narrow interval "
        "cannot establish performance on a new market shift.\n")
    families=["forest","boosting","neural"]
    fig,axes=plt.subplots(1,3,figsize=(6.6,1.95),sharey=True,layout="constrained")
    for ax,family in zip(axes,families):
        matrix=s.query("family==@family and memory!='frozen'").pivot(index="memory",columns="delay",values="pooled_ap").loc[["recent_4","recent_8","recent_12","expanding"]]
        image=ax.pcolormesh(np.arange(matrix.shape[1]+1)-.5, np.arange(matrix.shape[0]+1)-.5,
                            matrix, cmap="cividis", vmin=0, vmax=s.pooled_ap.max())
        ax.invert_yaxis()
        ax.set(xticks=range(len(matrix.columns)),xticklabels=matrix.columns,yticks=range(4),
               yticklabels=["4","8","12","Exp."],title=family.capitalize(),xlabel="Delay (steps)")
    axes[0].set_ylabel("Window (steps)")
    fig.colorbar(image,ax=axes,label="Late pooled AP",shrink=.85)
    save(fig,"heatmap")
    rows=[]
    for family in families:
        for delay in (1,4,8):
            q=s.query("family==@family and delay==@delay").set_index("memory")
            r=q.loc["recent_8"]
            rows.append([family.capitalize(),delay,f"{q.loc['frozen','pooled_ap']:.3f}",f"{r.pooled_ap:.3f}",
                         f"[{r.delta_vs_frozen_pooled_ap_lower:+.3f}, {r.delta_vs_frozen_pooled_ap_upper:+.3f}]",f"{r.mean_snapshot_ap:.3f}"])
    table("feedback","Uniform-delay replay in the late period. The recent window uses eight released snapshots. Intervals describe paired changes in pooled AP relative to a delay-matched frozen model.",
          ["Learner","Delay","Frozen AP","Recent AP","Gain interval","Recent snapshot AP"],rows)
    best=s.query("memory!='frozen'").sort_values("pooled_ap",ascending=False).iloc[0]
    primary=s.query("family=='boosting' and memory=='recent_8'").set_index("delay")
    frozen=s.query("family=='boosting' and memory=='frozen'").set_index("delay")
    fast,slow=primary.index.min(),primary.index.max()
    (GEN/"delay_text.tex").write_text(
        f"With a delay of {fast} step, the recent boosting model reached {primary.loc[fast,'pooled_ap']:.3f} "
        f"late pooled AP against {frozen.loc[fast,'pooled_ap']:.3f} for its frozen comparator. "
        f"At a delay of {slow} steps the same values were {primary.loc[slow,'pooled_ap']:.3f} "
        f"and {frozen.loc[slow,'pooled_ap']:.3f}. Mean snapshot AP for recent boosting was "
        f"{primary.loc[fast,'mean_snapshot_ap']:.3f} under the shortest delay and "
        f"{primary.loc[slow,'mean_snapshot_ap']:.3f} under the longest.\n")
    tuning=pd.read_csv(RESULTS/"phase3/neural/selection_full.csv")
    selected=tuning.loc[tuning.groupby("seed").validation_ap.idxmax(), "width"].unique()
    if len(selected) != 1:
        raise ValueError("Revise the abstract for mixed selected widths")
    frozen_ap=pd.read_csv(THREE/"model_metrics.csv").query("period=='all'").groupby("model").ap.mean()
    macros=dict(ForestAP=f"{frozen_ap.forest:.3f}", BoostAP=f"{frozen_ap.boosting:.3f}",
                GraphAP=f"{frozen_ap.full:.3f}", SelectedWidth=selected.item(),
                FastGainLower=f"{primary.loc[fast,'delta_vs_frozen_pooled_ap_lower']:.3f}",
                FastGainUpper=f"{primary.loc[fast,'delta_vs_frozen_pooled_ap_upper']:.3f}",
                FastDelay=fast, SlowDelay=slow, FastAP=f"{primary.loc[fast,'pooled_ap']:.3f}",
                FastFrozen=f"{frozen.loc[fast,'pooled_ap']:.3f}", SlowAP=f"{primary.loc[slow,'pooled_ap']:.3f}",
                PolicyWindow=protocol["picks"].split("recent-")[1].split()[0])
    (GEN/"headline.tex").write_text("".join("\\newcommand{\\"+k+"}{"+str(v)+"}\n" for k,v in macros.items()))
    b=pd.read_csv(FOUR/"tables/budget_summary.csv")
    q=b.query("selection == 'phase3_prespecified' and period == '43_49'")
    rows=[]
    fig,axes=plt.subplots(1,2,figsize=(6.0,2.1),layout="constrained")
    for (policy,g),color in zip(q.groupby("memory"),COLORS):
        title="Frozen" if policy=="frozen" else policy.replace("recent_","Window ")
        g=g.sort_values("budget")
        for r in g.itertuples():
            rows.append([title,f"{r.budget*100:g}",f"[{r.precision_lower:.3f}, {r.precision_upper:.3f}]",f"{r.recall_known:.3f}"])
        axes[0].fill_between(g.budget*100,g.precision_lower,g.precision_upper,alpha=.12,color=color)
        for field,ls in [("precision_lower","-"),("precision_upper",":")]:
            axes[0].plot(g.budget*100,g[field],ls=ls,color=color,marker=".",label=title if ls=="-" else None)
        axes[1].plot(g.budget*100,g.recall_known,color=color,marker="o",ms=3,label=title)
    for ax,yl in zip(axes,["Queue precision bounds","Known-positive recall"]):
        ax.set(xlabel="Review budget (%)",ylabel=yl,ylim=(0,1))
        ax.legend(frameon=False)
    save(fig,"budgets")
    retrospective = b[(b.selection=="retrospective_late_pooled_ap") & (b.period=="43_49") &
                      (b.family==best.family) & (b.delay==best.delay) & (b.memory==best.memory)]
    for r in retrospective.sort_values("budget").itertuples():
        rows.append([f"Retrospective: {r.family}, window {r.memory.split('_')[-1]}",
                     f"{r.budget*100:g}", f"[{r.precision_lower:.3f}, {r.precision_upper:.3f}]", f"{r.recall_known:.3f}"])
    table("budget",f"Uniform-delay replay. Late review queues for the prespecified boosting policy at delay {q.delay.iloc[0]} and its frozen comparator. The final rows show the window selected using late pooled AP. Bounds reflect unresolved outcomes.",
          ["Policy","Budget (\\%)","Precision bounds","Known-positive recall"],rows)


if __name__=="__main__":
    fixed()
    if "fixed" not in sys.argv:
        replay()
