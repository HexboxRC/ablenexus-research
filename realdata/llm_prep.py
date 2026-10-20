"""Prepare prompts for the B3 LLM baseline and score its answers.

Two modes:
  audit  -> the 84 unmodified test-split listings (R2 task)
  inject -> K replicates of the R3 injection task on the test split, with the
            same replicates also scored for AbleNexus-V and the other baselines,
            so the comparison is on identical corpora.

The LLM sees exactly what a single-listing method sees: the submission fields and
the specification rows verbatim. It never sees gold labels, audit labels, our
thresholds or the rest of the catalogue.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "..")
import real_eval as R  # noqa: E402
import real_inject as I  # noqa: E402
from atsim import metrics as M  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "llm"
FIELDS = ["name", "manufacturer", "seller_type", "country", "currency", "price_min", "price_max",
          "category", "declared_subcategory", "intended_use", "intended_users"]


def render(L, S, lid):
    r = L[L.listing_id == lid].iloc[0]
    lines = [f"{f}: {r[f]}" for f in FIELDS]
    for _, q in S[S.listing_id == lid].iterrows():
        v = f"{q.raw_value} {q.raw_unit}".strip()
        lines.append(f"spec | {q.raw_key} | {v}")
    return "\n".join(lines)


def test_split():
    L, S = R.load()
    sp = pd.read_csv("split.csv")
    L = L.merge(sp[["listing_id", "split"]])
    return L, S


def audit():
    L, S = test_split()
    Lt = L[L.split == "test"]
    items = [dict(listing_id=int(i), text=render(Lt, S, i)) for i in Lt.listing_id]
    json.dump(items, open(f"{OUT}/audit_prompts.json", "w"), indent=1)
    print(len(items), "listings")


def inject(reps=2, frac=0.2, seed=11):
    L0, S0 = test_split()
    base = L0[(L0.split == "test") & L0.audit.isin(["CLEAN", "DEFECT_OOS"])].listing_id.values
    ent = L0.set_index("listing_id")["entity_id"]
    partners = {i: [j for j in L0.listing_id if j != i and ent[j] == ent[i]] for i in L0.listing_id}
    rng = np.random.default_rng(seed)
    prompts, truth, rows = [], [], []
    for rep in range(reps):
        L, S = L0.copy(), S0.copy()
        k = max(1, int(round(frac * len(base))))
        chosen = rng.choice(base, k, replace=False)
        tr = {}
        for lid in chosen:
            for kind in list(rng.permutation(I.DEFECTS)):
                if I.inject(L, S, lid, kind, rng, partners):
                    tr[lid] = kind
                    break
        # our methods on this exact replicate
        res, _ = R.run_methods(L.drop(columns=["split"]), S, ref=False, seed=1000 + rep)
        mask = np.isin(L.listing_id.values, base)
        y = np.array([lid in tr for lid in L.listing_id.values])
        for mname, (f, s, _, _) in res.items():
            d = M.detection(y[mask], f[mask], s[mask])
            d.update(method=mname, rep=rep)
            rows.append(d)
        for lid in base:
            prompts.append(dict(rep=rep, listing_id=int(lid), text=render(L, S, lid)))
            truth.append(dict(rep=rep, listing_id=int(lid), defect=tr.get(lid, "")))
    json.dump(prompts, open(f"{OUT}/inject_prompts.json", "w"), indent=1)
    pd.DataFrame(truth).to_csv(f"{OUT}/inject_truth.csv", index=False)
    pd.DataFrame(rows).to_csv(f"{OUT}/inject_methods.csv", index=False)
    print(len(prompts), "prompts,", sum(1 for t in truth if t["defect"]), "injected")


def score():
    """Score llm/audit_answers.csv and llm/inject_answers.csv (listing_id[,rep],flag)."""
    out = []
    L, S = test_split()
    Lt = L[L.split == "test"].reset_index(drop=True)
    if os.path.exists(f"{OUT}/audit_answers.csv"):
        a = pd.read_csv(f"{OUT}/audit_answers.csv").set_index("listing_id").flag.astype(bool)
        lab = Lt.set_index("listing_id")["audit"]
        f = a.reindex(Lt.listing_id).fillna(False).values
        row = dict(method="B3 LLM zero-shot", reference=False, split="test", flagged=int(f.sum()))
        for c in ["DEFECT", "DEFECT_OOS", "CONFLICT", "CLEAN"]:
            sel = (lab.reindex(Lt.listing_id).values == c)
            row[c] = f"{int(f[sel].sum())}/{int(sel.sum())}"
        out.append(row)
        pd.DataFrame(out).to_csv(f"{OUT}/audit_scored.csv", index=False)
        print(row)
    if os.path.exists(f"{OUT}/inject_answers.csv"):
        ans = pd.read_csv(f"{OUT}/inject_answers.csv")
        tr = pd.read_csv(f"{OUT}/inject_truth.csv", keep_default_na=False)
        d = tr.merge(ans, on=["rep", "listing_id"], how="left")
        d["flag"] = d["flag"].fillna(False).astype(bool)
        d["y"] = d.defect.astype(str).str.len() > 0
        rows = []
        for rep, g in d.groupby("rep"):
            r = M.detection(g.y.values, g.flag.values, g.flag.values.astype(float))
            r.update(method="B3 LLM zero-shot", rep=rep)
            rows.append(r)
        pd.DataFrame(rows).to_csv(f"{OUT}/inject_scored.csv", index=False)
        per = d[d.y].groupby("defect").flag.agg(["mean", "size"]).rename(columns={"mean": "recall", "size": "n"})
        per.to_csv(f"{OUT}/inject_per_defect.csv")
        print(pd.DataFrame(rows).groupby("method")[["precision", "recall", "f1", "fpr", "leak"]].mean().round(3).to_string())
        print(per.round(2).to_string())


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else "audit"
    if cmd == "audit":
        audit()
    elif cmd == "inject":
        inject(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    else:
        score()
