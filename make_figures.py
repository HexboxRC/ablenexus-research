"""Build paper tables (LaTeX snippets) and figures from results/*.csv."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R, F, T = "results", "figures", "paper"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
MAIN = ["B0 Placeholder (current)", "B1 Static validation", "B2 Isolation Forest", "AbleNexus-V"]
SHORT = {"B0 Placeholder (current)": "B0 Placeholder", "B1 Static validation": "B1 Static rules",
         "B2 Isolation Forest": "B2 Isolation Forest", "AbleNexus-V": "AbleNexus-V (ours)"}
COL = {"B0 Placeholder (current)": "#9aa0a6", "B1 Static validation": "#6b8fbf",
       "B2 Isolation Forest": "#d99a3e", "AbleNexus-V": "#2e7d5b"}
DEF_LABEL = {"missing_required": "Missing field", "price_inversion": "Price inversion",
             "unit_mislabel": "Unit mislabel", "decimal_shift": "Decimal shift",
             "implausible_value": "Implausible value", "internal_inconsistency": "Internal inconsist.",
             "category_mismatch": "Category mismatch", "price_misrepresentation": "Price misrep.",
             "exaggerated_claim": "Exaggerated claim", "cross_listing_conflict": "Cross-listing conflict"}


def pm(s, d=3):
    return f"{s.mean():.{d}f}$\\pm${s.std(ddof=1):.{d}f}"


def main_table(df):
    lines = []
    for m in MAIN:
        g = df[df.method == m]
        name = SHORT[m] if m != "AbleNexus-V" else "\\textbf{AbleNexus-V (ours)}"
        lines.append(f"{name} & {pm(g.precision)} & {pm(g.recall)} & {pm(g.f1)} & "
                     f"{100*g.fpr.mean():.2f} & {g.auroc.mean():.3f} & {100*g.leak.mean():.2f} \\\\")
    open(f"{T}/tab_main.tex", "w").write("\n".join(lines) + "\n")


def ablation_table(df, th):
    full = df[df.method == "AbleNexus-V"].groupby("seed").f1.mean()
    order = ["V -fuzzy/dim-guided keys", "V -locale/unit normalisation", "V -constraints",
             "V -univariate", "V -conditional", "V -statistics(S4+S5)", "V -entity", "V -category"]
    lab = {"V -fuzzy/dim-guided keys": "$-$ S1 fuzzy/dimension-guided keys",
           "V -locale/unit normalisation": "$-$ S2 locale/unit normalisation",
           "V -constraints": "$-$ S3 cross-field constraints",
           "V -univariate": "$-$ S4 robust univariate",
           "V -conditional": "$-$ S5 conditional model",
           "V -statistics(S4+S5)": "$-$ S4 and S5",
           "V -entity": "$-$ S6 entity resolution",
           "V -category": "$-$ S7 category agreement"}
    lines = [f"Full pipeline & {full.mean():.3f} & -- & {df[df.method=='AbleNexus-V'].recall.mean():.3f} & "
             f"{100*df[df.method=='AbleNexus-V'].fpr.mean():.2f} \\\\ \\midrule"]
    for m in order:
        g = df[df.method == m].set_index("seed")
        d = (g.f1 - full).mean()
        lines.append(f"{lab[m]} & {g.f1.mean():.3f} & {d:+.3f} & {g.recall.mean():.3f} & {100*g.fpr.mean():.2f} \\\\")
    open(f"{T}/tab_ablation.tex", "w").write("\n".join(lines) + "\n")


def per_defect_fig(pdf):
    types = list(DEF_LABEL)
    fig, ax = plt.subplots(figsize=(3.45, 1.95))
    w = 0.2
    x = np.arange(len(types))
    for i, m in enumerate(MAIN):
        g = pdf[pdf.method == m]
        # pooled recall across seeds, weighted by counts
        vals = [(g[t] * g[t + "_n"]).sum() / g[t + "_n"].sum() for t in types]
        ax.bar(x + (i - 1.5) * w, vals, w, color=COL[m], label=SHORT[m], linewidth=0)
    ax.set_xticks(x)
    ax.set_xticklabels([DEF_LABEL[t] for t in types], rotation=40, ha="right", fontsize=6.5)
    ax.set_ylabel("Recall (single-defect listings)")
    ax.set_ylim(0, 1.05)
    ax.yaxis.grid(True, linewidth=0.3, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout(pad=0.2)
    fig.savefig(f"{F}/per_defect.pdf")
    fig.savefig(f"{F}/per_defect.png", dpi=200)


def sweep_fig(sw):
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=True)
    for ax, kind, xl in [(axes[0], "prevalence", "Defect prevalence"),
                         (axes[1], "heterogeneity", "Heterogeneity multiplier")]:
        g = sw[sw.kind == kind]
        for m in MAIN:
            h = g[g.method == m].groupby("value").f1
            mu, sd = h.mean(), h.std(ddof=1)
            ax.errorbar(mu.index, mu.values, yerr=sd.values, color=COL[m], marker="o", ms=2.5,
                        lw=1, capsize=1.5, label=SHORT[m])
        ax.set_xlabel(xl)
        ax.yaxis.grid(True, linewidth=0.3, alpha=0.6)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("F1")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=6, frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(pad=0.2, rect=(0, 0, 1, 0.84))
    fig.savefig(f"{F}/sweeps.pdf")
    fig.savefig(f"{F}/sweeps.png", dpi=200)


if __name__ == "__main__":
    import os
    df = pd.read_csv(f"{R}/main.csv")
    th = json.load(open(f"{R}/thresholds.json"))
    main_table(df)
    ablation_table(df, th)
    per_defect_fig(pd.read_csv(f"{R}/per_defect.csv"))
    if os.path.exists(f"{R}/sweeps.csv"):
        sweep_fig(pd.read_csv(f"{R}/sweeps.csv"))
    print(df.groupby("method")[["precision", "recall", "f1", "fpr", "auroc", "auprc", "leak"]].agg(["mean", "std"]).round(4).to_string())
