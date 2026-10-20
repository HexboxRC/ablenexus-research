"""Run all experiments for the AbleNexus-V paper. Results -> results/*.json|csv.

Protocol
  * validation corpus (seed 100, N=50k): all thresholds are tuned here, per method
    and per ablation variant, by grid search maximising listing-level F1;
  * test corpora (seeds 1..5, N=100k each): every reported number;
  * robustness sweeps reuse the validation thresholds unchanged.
"""
from __future__ import annotations

import itertools
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

from atsim import baselines as B
from atsim import metrics as M
from atsim import pipeline as P
from atsim.generate import DEFECT_TYPES, generate

warnings.filterwarnings("ignore")
OUT = "results"
N_VAL, N_TEST = 50_000, 100_000
TEST_SEEDS = [1, 2, 3, 4, 5]

GRID = dict(tau_u=[2.5, 3, 3.5, 4, 5, 6, 8], tau_c=[2.5, 3, 3.5, 4, 5, 6, 8, 10, 12], delta=[0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.7],
            cat=[0.1, 0.15, 0.25, 0.35, 0.5])

# decision-level ablations (evidence computed once, channel dropped at decision)
DEC_ABL = {
    "full": {},
    "-constraints": dict(constraint_violation=False),
    "-univariate": dict(univariate=False),
    "-conditional": dict(conditional=False),
    "-entity": dict(entity=False),
    "-category": dict(category=False),
    "-statistics(S4+S5)": dict(univariate=False, conditional=False),
}
# evidence-level ablations (pipeline re-run with a stage disabled)
EV_ABL = {
    "-fuzzy/dim-guided keys": dict(fuzzy=False, dim_guided=False),
    "-locale/unit normalisation": dict(robust_parse=False),
}


def f1_fast(y, f):
    tp = np.count_nonzero(y & f); fp = np.count_nonzero(~y & f); fn = np.count_nonzero(y & ~f)
    return 2 * tp / max(1, 2 * tp + fp + fn)


def tune(ev, y, use=None):
    best = None
    for vals in itertools.product(*GRID.values()):
        th = dict(zip(GRID.keys(), vals))
        d = P.decide(ev, th, use)
        f1 = f1_fast(y, d.flag.values)
        if best is None or f1 > best[0]:
            best = (f1, th)
    return best[1]


def tune_if(raw, y):
    best = None
    for q in np.arange(0.70, 0.995, 0.01):
        d = B.b2_decide(raw, q)
        f1 = f1_fast(y, d.flag.values)
        if best is None or f1 > best[0]:
            best = (f1, float(q))
    return best[1]


def evaluate_all(L, S, th, seed):
    """Run every method on one corpus. Returns {method: (flag, score)} and ev."""
    y = L["is_defective"].values
    res = {}
    t0 = time.time()
    ev = P.run(L, S, dict(seed=seed))
    t_full = time.time() - t0
    b0 = B.b0_placeholder(L)
    res["B0 Placeholder (current)"] = (b0.flag.values, b0.score.values)
    b1 = B.b1_static(L, S)
    res["B1 Static validation"] = (b1.flag.values, b1.score.values)
    raw = B.b2_iforest(L, S, ev=ev, seed=seed)
    d2 = B.b2_decide(raw, th["if_q"])
    res["B2 Isolation Forest"] = (d2.flag.values, d2.score.values)
    for name, use in DEC_ABL.items():
        d = P.decide(ev, th["abl"][name], use)
        res["AbleNexus-V" if name == "full" else f"V {name}"] = (d.flag.values, d.score.values)
    return res, ev, t_full


def main(stage="all"):
    import os
    os.makedirs(OUT, exist_ok=True)
    log = {}

    resume = stage == "resume"
    if resume:
        th = json.load(open(f"{OUT}/thresholds.json"))
    else:
      # ---------------- validation / tuning ----------------
      print("validation corpus ...", flush=True)
      Lv, Sv = generate(N_VAL, seed=100)
      yv = Lv["is_defective"].values
      evv = P.run(Lv, Sv, dict(seed=100))
      th = {"abl": {name: tune(evv, yv, use) for name, use in DEC_ABL.items()}}
      th["if_q"] = tune_if(B.b2_iforest(Lv, Sv, ev=evv, seed=100), yv)
      for name, cfg in EV_ABL.items():
          e = P.run(Lv, Sv, dict(cfg, seed=100))
          th["abl"][name] = tune(e, yv)
      json.dump(th, open(f"{OUT}/thresholds.json", "w"), indent=1)
      print("thresholds", th, flush=True)

    # ---------------- test corpora ----------------
    rows, perdef, canon, er_rows, boots = [], [], [], [], []
    done = set()
    if resume:
        rd = lambda f: pd.read_csv(f"{OUT}/{f}.csv").to_dict("records")
        rows, perdef, canon, er_rows, boots = (rd(f) for f in ["main", "per_defect", "canonicalisation", "entity_resolution", "bootstrap"])
        done = {r["seed"] for r in er_rows}
    for seed in TEST_SEEDS:
        if seed in done:
            continue
        print("test seed", seed, flush=True)
        L, S = generate(N_TEST, seed=seed)
        y = L["is_defective"].values
        res, ev, t_full = evaluate_all(L, S, th, seed)
        for name, cfg in EV_ABL.items():
            e = P.run(L, S, dict(cfg, seed=seed))
            d = P.decide(e, th["abl"][name])
            res[f"V {name}"] = (d.flag.values, d.score.values)
        for m, (f, s) in res.items():
            r = M.detection(y, f, s)
            r.update(method=m, seed=seed)
            rows.append(r)
            pdr = M.per_defect_recall(L, f, DEFECT_TYPES)
            pdr.update(method=m, seed=seed)
            perdef.append(pdr)
        # paired bootstrap: proposed vs each baseline
        for base in ["B0 Placeholder (current)", "B1 Static validation", "B2 Isolation Forest"]:
            mu, lo, hi = M.bootstrap_f1_diff(y, res["AbleNexus-V"][0], res[base][0], n=500, seed=seed)
            boots.append(dict(seed=seed, baseline=base, diff=mu, lo=lo, hi=hi))

        # canonicalisation / normalisation accuracy
        for label, cfg in [("AbleNexus-V", {}), ("exact seed aliases", dict(fuzzy=False, dim_guided=False)),
                           ("naive number parse", dict(robust_parse=False))]:
            e = ev if label == "AbleNexus-V" else P.run(L, S, dict(cfg, univariate=False, conditional=False,
                                                                     entity=False, category=False, seed=seed))
            sp = P.aux(e)["specs"].iloc[:len(S)]
            ok = (sp["attr"].values == S["true_attr"].values) | (pd.isna(sp["attr"].values) & (S["true_attr"].values == "other"))
            unseen = S["unseen_alias"].values
            tv = S["true_value"].values
            schema = S["true_attr"].values != "other"
            vok = ok & (np.abs(sp["value"].values / tv - 1) < 0.01)
            canon.append(dict(seed=seed, method=label, key_acc=ok[schema].mean(), key_acc_seen=ok[schema & ~unseen].mean(),
                              key_acc_unseen=ok[schema & unseen].mean(), distractor_ok=ok[~schema].mean(),
                              value_acc=vok[schema].mean(), value_acc_given_key=vok[schema & ok].mean()))
        # entity-resolution quality
        blk = ev["block"].values
        ent = L["entity_id"].values
        dfb = pd.DataFrame({"b": blk, "e": ent})
        same_b = dfb.groupby("b").size()
        pairs_b = int((same_b * (same_b - 1) / 2).sum())
        pairs_e = int((dfb.groupby("e").size().pipe(lambda s: s * (s - 1) / 2)).sum())
        tp_pairs = int((dfb.groupby(["b", "e"]).size().pipe(lambda s: s * (s - 1) / 2)).sum())
        n = len(L)
        er_rows.append(dict(seed=seed, pair_precision=tp_pairs / max(1, pairs_b),
                            pair_recall=tp_pairs / max(1, pairs_e),
                            reduction_ratio=1 - pairs_b / (n * (n - 1) / 2),
                            candidate_pairs=pairs_b, true_pairs=pairs_e, t_pipeline=t_full))
        pd.DataFrame(rows).to_csv(f"{OUT}/main.csv", index=False)
        pd.DataFrame(perdef).to_csv(f"{OUT}/per_defect.csv", index=False)
        pd.DataFrame(canon).to_csv(f"{OUT}/canonicalisation.csv", index=False)
        pd.DataFrame(er_rows).to_csv(f"{OUT}/entity_resolution.csv", index=False)
        pd.DataFrame(boots).to_csv(f"{OUT}/bootstrap.csv", index=False)
    print("done main", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
