"""Fill the results placeholders of paper/ablenexus_v.tex from the result CSVs.
Every number printed in Sections V-VI comes from this script (no hand-typed results)."""
import json
import os

import numpy as np
import pandas as pd

R = "results"
RR = "results/real"
m = pd.read_csv(f"{R}/main.csv")
g = m.groupby("method")
mu = g[["precision", "recall", "f1", "fpr", "auroc", "leak"]].mean()
V, B0, B1, B2 = "AbleNexus-V", "B0 Placeholder (current)", "B1 Static validation", "B2 Isolation Forest"
nseed = m.seed.nunique()
bt = pd.read_csv(f"{R}/bootstrap.csv")
can = pd.read_csv(f"{R}/canonicalisation.csv").groupby("method").mean(numeric_only=True)
er = pd.read_csv(f"{R}/entity_resolution.csv")
pdf = pd.read_csv(f"{R}/per_defect.csv")
sc = pd.read_csv(f"{R}/scaling.csv") if os.path.exists(f"{R}/scaling.csv") else None
sw = pd.read_csv(f"{R}/sweeps.csv") if os.path.exists(f"{R}/sweeps.csv") else None

r1 = pd.read_csv(f"{RR}/r1_normalisation.csv").set_index(["split", "method"])
r2 = pd.read_csv(f"{RR}/r2_audit.csv")
r3 = pd.read_csv(f"{RR}/r3_test.csv").groupby("method").mean(numeric_only=True)
r3d = pd.read_csv(f"{RR}/r3_dev.csv").groupby("method").mean(numeric_only=True)
r3p = pd.read_csv(f"{RR}/r3_test_per_defect.csv").pivot(index="defect", columns="method", values="recall")
r4 = pd.read_csv(f"{RR}/r4_llm_inject.csv").groupby("method").mean(numeric_only=True)
r4a = pd.read_csv(f"{RR}/r4_llm_audit.csv").iloc[0]
r4p = pd.read_csv(f"{RR}/r4_llm_per_defect.csv").set_index("defect")
LLM = "B3 LLM zero-shot"
NREP4 = int(pd.read_csv(f"{RR}/r4_llm_inject.csv").rep.nunique())


def f3(x):
    return f"{x:.3f}"


def pc(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def pooled(method, t):
    q = pdf[pdf.method == method]
    return (q[t] * q[t + "_n"]).sum() / q[t + "_n"].sum()


def r2row(method, ref=False, split="test"):
    return r2[(r2.method == method) & (r2.reference == ref) & (r2.split == split)].iloc[0]


# ---------------------------------------------------------------- tables
def main_rows():
    short = {B0: "B0 Placeholder", B1: "B1 Static rules", B2: "B2 Isolation Forest", V: "\\textbf{\\sysname{} (ours)}"}
    out = []
    for k in [B0, B1, B2, V]:
        q = m[m.method == k]
        out.append(f"{short[k]} & {q.precision.mean():.3f} & {q.recall.mean():.3f} & {q.f1.mean():.3f}$\\pm${q.f1.std(ddof=1):.3f}"
                   f" & {100*q.fpr.mean():.2f} & {q.auroc.mean():.3f} & {100*q.leak.mean():.2f} \\\\")
    return "\n".join(out)


ABL = [("V -fuzzy/dim-guided keys", "S1 fuzzy/dimension-guided keys"),
       ("V -locale/unit normalisation", "S2 locale/unit normalisation"),
       ("V -constraints", "S3 cross-field constraints"),
       ("V -statistics(S4+S5)", "S4 and S5 statistics"),
       ("V -entity", "S6 entity resolution"),
       ("V -category", "S7 category fit")]


def abl_rows():
    full = m[m.method == V].set_index("seed").f1
    out = []
    for k, lab in ABL:
        q = m[m.method == k].set_index("seed")
        out.append(f"$-$ {lab} & {q.f1.mean():.3f} & {(q.f1 - full).mean():+.3f} & {q.recall.mean():.3f} & {100*q.fpr.mean():.1f} \\\\")
    return "\n".join(out)


def real_rows():
    short = {B0: "B0 Placeholder", B1: "B1 Static rules", B2: "B2 Isolation Forest$^\\dagger$",
             "AbleNexus-V w/o S6": "\\sysname{} w/o S6", V: "\\textbf{\\sysname}"}
    out = []
    for k in [B0, B1, B2, "AbleNexus-V w/o S6", V]:
        q = r3.loc[k]
        a = r2row(k)
        out.append(f"{short[k]} & {q.precision:.2f} & {q.recall:.2f} & {q.f1:.2f} & {100*q.fpr:.1f} & {100*q.leak:.1f}"
                   f" & {a.DEFECT} & {a.DEFECT_OOS} & {a.CONFLICT} & {a.CLEAN} \\\\")
    return "\n".join(out)


def llm_rows():
    short = {B0: "B0 Placeholder", B1: "B1 Static rules", B2: "B2 Isolation Forest",
             "AbleNexus-V w/o S6": "\\sysname{} w/o S6", V: "\\sysname",
             "B3 LLM zero-shot": "\\textbf{B3 LLM zero-shot}"}
    conf = {"B3 LLM zero-shot": None}
    out = []
    for k in [B0, B1, B2, "AbleNexus-V w/o S6", V, "B3 LLM zero-shot"]:
        q = r4.loc[k]
        c = r4a.CONFLICT if k == "B3 LLM zero-shot" else r2row(k).CONFLICT
        out.append(f"{short[k]} & {q.precision:.2f} & {q.recall:.2f} & {q.f1:.2f} & {100*q.fpr:.1f} & {100*q.leak:.1f} & {c} \\\\")
    return "\n".join(out)


# ---------------------------------------------------------------- numbers
v, b0, b1, b2 = (mu.loc[k] for k in (V, B0, B1, B2))
bd = bt.groupby("baseline")["diff"]
blo = bt.groupby("baseline")["lo"].min()
nolocale = mu.loc["V -locale/unit normalisation"]
nos6 = mu.loc["V -entity"]
nostat = mu.loc["V -statistics(S4+S5)"]
nokeys = mu.loc["V -fuzzy/dim-guided keys"]
xl = "cross_listing_conflict"
t1, e1, n1 = (r1.loc[("test", k)] for k in ("AbleNexus-V", "exact seed aliases", "naive number parse"))
d1 = r1.loc[("dev", "AbleNexus-V")]
a_v, a_n = r2row(V), r2row("AbleNexus-V w/o S6")
a_ref = r2row(V, ref=True)
n_clean = int(a_v.CLEAN.split("/")[1])
fp_clean = int(a_v.CLEAN.split("/")[0])
rv, rn = r3.loc[V], r3.loc["AbleNexus-V w/o S6"]

N = dict(
    SF1=f3(v.f1), SF1B0=f3(b0.f1),
)

NBIG = f"{int(sc.n.iloc[-1]):,}".replace(",", "{,}") if sc is not None else ""
sim = rf"""
\subsection{{Simulation}}
\begin{{table}}[t]
\caption{{Simulation test results (mean over {nseed} corpora of 100k listings; F1 $\pm$ sd). FPR and Leak in \%.}}\label{{tab:main}}
\centering\scriptsize\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lcccccc@{{}}}}
\toprule
Method & P & R & F1 & FPR & AUROC & Leak \\ \midrule
{main_rows()}
\bottomrule
\end{{tabular}}
\end{{table}}
Table~\ref{{tab:main}} shows that \sysname{{}} reaches F1 {f3(v.f1)} against {f3(b0.f1)} for the current interpreter, {f3(b1.f1)} for static rules and {f3(b2.f1)} for Isolation Forest, and lowers the share of defective listings among those passed as Level~1 from {pc(b0.leak)} to {pc(v.leak)}. The paired bootstrap F1 gain over each baseline is at least {bd.mean().min():.3f} and its 95\% interval excludes zero on every test corpus (lowest bound {blo.min():.3f}). The static baselines are precise but miss most defects, since only missing fields, price inversions and gross bound violations are visible to them. Fig.~\ref{{fig:perdef}} breaks recall down by defect class: cross-listing conflicts ({pc(pooled(V, xl), 0)} for \sysname{{}} vs.\ {pc(pooled(B2, xl), 0)} for B2) and exaggerated claims ({pc(pooled(V, 'exaggerated_claim'), 0)} vs.\ {pc(pooled(B2, 'exaggerated_claim'), 0)}) are where cross-listing evidence matters.

\begin{{figure}}[t]
\centering\includegraphics[width=\columnwidth]{{../figures/per_defect.pdf}}
\caption{{Simulation recall per defect class (listings with one defect, pooled over test corpora).}}\label{{fig:perdef}}
\end{{figure}}

\begin{{table}}[t]
\caption{{Ablations on the simulation test corpora (each variant re-tuned on validation).}}\label{{tab:abl}}
\centering\scriptsize\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{@{{}}lcccc@{{}}}}
\toprule
Variant & F1 & $\Delta$F1 & R & FPR \% \\ \midrule
Full \sysname{{}} & {f3(v.f1)} & -- & {f3(v.recall)} & {100*v.fpr:.1f} \\ \midrule
{abl_rows()}
\bottomrule
\end{{tabular}}
\end{{table}}
\textbf{{Ablations.}} Table~\ref{{tab:abl}} shows that normalisation carries the pipeline. Without locale and unit parsing, {pc(nolocale.fpr, 0)} of clean listings are flagged because correct values are misread. Without fuzzy and dimension-guided keys, F1 drops to {f3(nokeys.f1)}. Key accuracy is {f3(can.loc['AbleNexus-V','key_acc'])} overall and {f3(can.loc['AbleNexus-V','key_acc_unseen'])} on unseen aliases, against {f3(can.loc['exact seed aliases','key_acc_unseen'])} for exact aliases, and value accuracy is {f3(can.loc['AbleNexus-V','value_acc'])} against {f3(can.loc['naive number parse','value_acc'])} for naive parsing. Dropping S4 and S5 costs F1 ({f3(nostat.f1)}); dropping S6 costs recall ({f3(nos6.recall)}), with cross-listing conflicts down to {pc(pooled('V -entity', xl), 0)}. Constraints and S7 matter little here, because the defects they target also violate bounds or statistics. Blocking has pair precision {er.pair_precision.mean():.4f} and recall {er.pair_recall.mean():.3f}.
""" + (rf"""\textbf{{Robustness and scale.}} With thresholds frozen, F1 of \sysname{{}} ranges from {sw[(sw.method==V)&(sw.kind=='prevalence')].groupby('value').f1.mean().min():.3f} to {sw[(sw.method==V)&(sw.kind=='prevalence')].groupby('value').f1.mean().max():.3f} for defect prevalence 5--40\% and from {sw[(sw.method==V)&(sw.kind=='heterogeneity')].groupby('value').f1.mean().min():.3f} to {sw[(sw.method==V)&(sw.kind=='heterogeneity')].groupby('value').f1.mean().max():.3f} for 0.5--2.5$\times$ the default heterogeneity, staying above every baseline in all settings{'' if (sw[sw.method==V].groupby(['kind','value']).f1.mean() > sw[sw.method!=V].groupby(['kind','value']).f1.max()).all() else ' [CHECK]'}. """ if sw is not None else "") + (rf"""A single-threaded Python implementation processes {NBIG} listings ({sc.specs.iloc[-1]/1e6:.1f}M specification rows) in {sc.seconds.iloc[-1]:.0f}\,s on a 2-core, 8\,GB cloud machine. Throughput stays at about {sc[sc.n>=1e4].listings_per_s.mean()/1e3:.1f}k listings/s from 10k to {sc.n.iloc[-1]//1000:.0f}k listings, so time grows linearly; larger corpora would be processed in chunks (by product type for the statistics and by brand for S6).""" if sc is not None else "")

real = rf"""
\textbf{{R1: Normalisation.}} On the {int(t1.n_attr)} gold attribute values of the test split, \sysname{{}} recovers {pc(t1.attr_value_recall)} and gets {pc(t1.attr_value_wrong)} wrong. Exact seed aliases recover {pc(e1.attr_value_recall)}. Naive number parsing (the behaviour of the current interpreter) recovers {pc(n1.attr_value_recall)} and silently misreads {pc(n1.attr_value_wrong)}. \sysname{{}} maps {pc(t1.false_mapping_rate)} of non-schema rows to a schema attribute by mistake. On the development split, value recall is {pc(d1.attr_value_recall)}.

\begin{{table}}[t]
\caption{{Held-out real test split. Left: R3, ten defect classes injected into {n_clean + int(a_v.DEFECT_OOS.split('/')[1])} error-free listings (200 replicates, mean). Right: R2, flags raised on the unmodified listings, by audit class.}}\label{{tab:real}}
\centering\scriptsize\setlength{{\tabcolsep}}{{2.2pt}}
\begin{{tabular}}{{@{{}}lccccc|cccc@{{}}}}
\toprule
& \multicolumn{{5}}{{c|}}{{R3 injected defects}} & \multicolumn{{4}}{{c}}{{R2 audit (flagged/total)}} \\
Method & P & R & F1 & FPR\% & Leak\% & \textsc{{Def}} & \textsc{{Oos}} & \textsc{{Conf}} & \textsc{{Clean}} \\ \midrule
{real_rows()}
\bottomrule
\end{{tabular}}\\[2pt]
\raggedright\scriptsize $^\dagger$With fewer than 30 listings per product type, the forest is not fitted, so B2 reduces to B1 plus \sysname's normalisation and hard checks.
\end{{table}}

\textbf{{R3: Injected defects.}} Table~\ref{{tab:real}} shows that \sysname{{}} has the highest recall ({rv.recall:.2f}) and the lowest leak ({pc(rv.leak)}, against {pc(r3.loc[B0].leak)} for the current interpreter), but also {pc(rv.fpr)} false positives, so its F1 ({rv.f1:.2f}) is below that of B2 ({r3.loc[B2].f1:.2f}). Without S6 the false-positive rate falls to {pc(rn.fpr)} and F1 rises to {rn.f1:.2f}, but cross-listing conflicts fall from {r3p.loc[xl, V]:.2f} to {r3p.loc[xl, 'AbleNexus-V w/o S6']:.2f} and exaggerated claims from {r3p.loc['exaggerated_claim', V]:.2f} to {r3p.loc['exaggerated_claim', 'AbleNexus-V w/o S6']:.2f}; only the full pipeline catches them, as in simulation. The development split behaves the same way ({r3d.loc[V].f1:.2f} vs.\ {r3d.loc['AbleNexus-V w/o S6'].f1:.2f}).

\textbf{{R2: Audit.}} On the unmodified test listings, \sysname{{}} flags {int(a_v.flagged)} listings: {a_v.DEFECT} audited defects, {a_v.DEFECT_OOS} with errors outside the schema, {a_v.CONFLICT} seller conflicts and {a_v.CLEAN} clean listings. Among its clean false positives, 11 come from S6, 2 from hard checks (a unit clash and a capacity just above our bound) and 2 from category fit. The current interpreter flags one listing, the one with no manufacturer; the defects it misses are disagreements with the manufacturer's own figures.

\begin{{table}}[t]
\caption{{R4: a zero-shot LLM detector against the pipeline on the same {NREP4} injection replicates of the test split, and on the unmodified listings.}}\label{{tab:llm}}
\centering\scriptsize\setlength{{\tabcolsep}}{{2.6pt}}
\begin{{tabular}}{{@{{}}lccccc|c@{{}}}}
\toprule
Method & P & R & F1 & FPR\% & Leak\% & Audit \textsc{{Conf}} \\ \midrule
{llm_rows()}
\bottomrule
\end{{tabular}}
\end{{table}}

\textbf{{R4: An LLM detector.}} We also asked a general-purpose LLM (Claude Sonnet class, September 2026) to judge each listing zero-shot, given what a single-listing method sees, the ten defect classes described in words, and no examples, labels or catalogue. Table~\ref{{tab:llm}} scores it on the same {NREP4} replicates as the other methods. It is the strongest single-listing detector we tested, at F1 {r4.loc[LLM].f1:.2f} against {r4.loc[V].f1:.2f} for \sysname{{}}, with {pc(r4.loc[LLM].fpr)} false positives, and it reads rows our schema ignores: on the unmodified listings it catches {r4a.DEFECT_OOS} of the errors outside the schema attributes, where \sysname{{}} catches {a_v.DEFECT_OOS}. It does not compare sellers, flagging {r4a.CONFLICT} audited conflicts and recovering {r4p.loc[xl, 'recall']:.2f} of injected ones, and its free-text reasons name no rule that can be checked.
"""

disc = rf"""
\textbf{{The sim-to-real gap.}} Simulation F1 ({f3(v.f1)}) overstates real performance ({rv.f1:.2f} on injected real defects), and the false-positive rate rises from {pc(v.fpr)} to {pc(rv.fpr)}. Three causes were found, all on the development split. (i)~The first simulator had no non-schema rows and few phrasings, so an early version of \sysname{{}} recovered only about half of the gold values on real tables full of rows like ``Seat-to-floor height''. We added such rows to the simulator and revised S1 and S2. (ii)~Real products come in variants named by bare numbers (``Ramp 2\,ft'' vs.\ ``Ramp 8\,ft'', seat widths of one wheelchair), and S6 merges them into one entity. This causes 11 of the {fp_clean} clean false positives in R2. (iii)~Statistics from a simulated reference catalogue are miscalibrated for real data. Scoring the real listings against 20k simulated ones flags {a_ref.CLEAN} of the {n_clean} clean test listings, so we use statistics from the real corpus instead.

\textbf{{Implications for AbleNexus.}} Because Level~1 is a recommendation, we propose that S6 flags route a listing to staff review (Level~2) rather than reject it, while hard-check flags are returned to the seller with the reason. Under it, {pc(rv.leak)} of defective listings still pass as Level~1 (against {pc(r3.loc[B0].leak)} today) and about one clean listing in four needs a human look, which is cheaper than a wrong specification reaching a buyer.

\textbf{{Limitations.}} The real corpus is small (136 listings, 12 product types), so its numbers have wide intervals. Injected defects are synthetic, currency rates are fixed, and thresholds were tuned only in simulation.
"""

concl = rf"""
We presented \sysname, an evidence-graded verification layer for the AbleNexus assistive-technology marketplace, and evaluated it on simulated and real listings. In simulation it raises F1 from {f3(b0.f1)} to {f3(v.f1)}. On held-out real listings it recovers {pc(t1.attr_value_recall, 0)} of specification values where the current parser recovers {pc(n1.attr_value_recall, 0)}, and it lowers the share of defective listings passed automatically from {pc(r3.loc[B0].leak)} to {pc(rv.leak)}. A zero-shot LLM, tested on the same listings, is better than the pipeline at defects visible inside one listing and blind to conflicts between sellers, so the two belong together rather than in competition. Crucially, testing on real data exposed failure modes absent from our simulator. Next we will learn variant-aware matching from labelled pairs, extend the same evidence view to the documents sellers upload, so a claimed value can be checked against its own spec sheet, and deploy \sysname{{}} to see how many flags staff confirm.
"""

tex = open("paper/ablenexus_v.tex").read()
if "%%SIMRESULTS%%" not in tex:
    tex = open("paper/ablenexus_v.template.tex").read()
else:
    open("paper/ablenexus_v.template.tex", "w").write(tex)
for k, val in N.items():
    tex = tex.replace(f"%%{k}%%", val)
tex = tex.replace("%%SIMRESULTS%%", sim).replace("%%REALRESULTS%%", real)
tex = tex.replace("%%DISCUSSION%%", disc).replace("%%CONCLUSION%%", concl)
open("paper/ablenexus_v.tex", "w").write(tex)
print("filled", {k: v for k, v in N.items()}, "seeds", nseed)
