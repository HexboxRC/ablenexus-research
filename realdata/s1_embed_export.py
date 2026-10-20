"""Export the full S1 embedding-probe data: per-row scores and every summary.

Writes to ../results/real/:
  s1_embed_rows_{dev,test}.csv   one row per specification row, with the alias
                                 score, the cosine score and the raw dot score,
                                 the attribute each would pick, and the gold label
  s1_embed_sweep.csv             threshold sweep on dev for cosine and raw dot
  s1_embed_summary.csv           dev-tuned thresholds applied to dev and test
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "..")
import s1_embed_probe as Pb  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "../results/real"
TH_LEX = 0.62


def rows_for(split):
    """Per-row scores under both scalings, joined on the same rows."""
    Pb.NORMALISE = True
    Pb.BANK = Pb.attr_bank()
    _, cos = Pb.run(split)
    Pb.NORMALISE = False
    Pb.BANK = Pb.attr_bank()
    _, raw = Pb.run(split)
    d = cos.rename(columns={"emb_a": "cos_attr", "emb_s": "cos_score"})[
        ["key", "gold", "schema", "lex_a", "lex_s", "cos_attr", "cos_score"]]
    d = d.rename(columns={"lex_a": "alias_attr", "lex_s": "alias_score"})
    d["dot_attr"] = raw["emb_a"].values
    d["dot_score"] = raw["emb_s"].values
    d["split"] = split
    return d


def score(d, col, th):
    hit = d[f"{col}_score"].values >= th
    pred = np.where(hit, d[f"{col}_attr"].values, None)
    ok = np.array([p is not None and p in str(g).split("|") for p, g in zip(pred, d.gold)])
    s = d.schema.values
    return dict(n_schema=int(s.sum()), correct=int(ok[s].sum()), unmapped=int((~hit & s).sum()),
                wrong=int((hit & s & ~ok).sum()), n_other=int((~s).sum()),
                false_mapped=int((hit & ~s).sum()))


if __name__ == "__main__":
    D = {s: rows_for(s) for s in ("dev", "test")}
    for s, d in D.items():
        d.to_csv(f"{OUT}/s1_embed_rows_{s}.csv", index=False)

    sweep = []
    for th in np.round(np.arange(0.40, 0.91, 0.05), 2):
        r = score(D["dev"], "cos", th); r.update(scorer="cosine", threshold=float(th)); sweep.append(r)
    for th in [0, 100, 300, 600, 900, 1200, 1500, 1800, 2100]:
        r = score(D["dev"], "dot", th); r.update(scorer="raw dot", threshold=float(th)); sweep.append(r)
    sw = pd.DataFrame(sweep)[["scorer", "threshold", "correct", "n_schema", "unmapped", "wrong",
                              "false_mapped", "n_other"]]
    sw.to_csv(f"{OUT}/s1_embed_sweep.csv", index=False)

    # dev-tuned thresholds: maximise (correct - false_mapped) on dev
    best = {}
    for name in ("cosine", "raw dot"):
        g = sw[sw.scorer == name].copy()
        g["net"] = g.correct - g.false_mapped
        best[name] = float(g.sort_values("net", ascending=False).iloc[0].threshold)

    out = []
    for s, d in D.items():
        r = score(d, "alias", TH_LEX); r.update(scorer="alias score (current S1)", threshold=TH_LEX, split=s); out.append(r)
        r = score(d, "cos", best["cosine"]); r.update(scorer="cosine", threshold=best["cosine"], split=s); out.append(r)
        r = score(d, "dot", best["raw dot"]); r.update(scorer="raw dot", threshold=best["raw dot"], split=s); out.append(r)
        # hybrid: alias wins, cosine only adds candidates
        hit = (d.alias_score.values >= TH_LEX) | (d.cos_score.values >= best["cosine"])
        pred = np.where(d.alias_score.values >= TH_LEX, d.alias_attr.values,
                        np.where(d.cos_score.values >= best["cosine"], d.cos_attr.values, None))
        ok = np.array([p is not None and p in str(g).split("|") for p, g in zip(pred, d.gold)])
        sc = d.schema.values
        out.append(dict(scorer="alias + cosine", threshold=best["cosine"], split=s, n_schema=int(sc.sum()),
                        correct=int(ok[sc].sum()), unmapped=int((~hit & sc).sum()),
                        wrong=int((hit & sc & ~ok).sum()), n_other=int((~sc).sum()),
                        false_mapped=int((hit & ~sc).sum())))
    su = pd.DataFrame(out)[["split", "scorer", "threshold", "correct", "n_schema", "unmapped", "wrong",
                            "false_mapped", "n_other"]]
    su.to_csv(f"{OUT}/s1_embed_summary.csv", index=False)
    print("dev-tuned thresholds:", best)
    print(su.to_string(index=False))
