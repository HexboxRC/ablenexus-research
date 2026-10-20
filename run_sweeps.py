"""Robustness sweeps (prevalence, heterogeneity) and scalability benchmark.
Thresholds are frozen from results/thresholds.json (tuned at prevalence 0.2, het 1.0)."""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd

from atsim import baselines as B
from atsim import metrics as M
from atsim import pipeline as P
from atsim.generate import generate

warnings.filterwarnings("ignore")
OUT = "results"
N = 50_000
SEEDS = [1, 2, 3]


def sweep():
    th = json.load(open(f"{OUT}/thresholds.json"))
    rows = []
    settings = [("prevalence", p, dict(prevalence=p)) for p in [0.05, 0.1, 0.2, 0.3, 0.4]] + \
               [("heterogeneity", h, dict(het=h)) for h in [0.5, 1.0, 1.5, 2.0, 2.5]]
    for kind, val, kw in settings:
        for seed in SEEDS:
            L, S = generate(N, seed=1000 + seed, **kw)
            y = L["is_defective"].values
            ev = P.run(L, S, dict(seed=seed))
            d = P.decide(ev, th["abl"]["full"])
            b0 = B.b0_placeholder(L)
            b1 = B.b1_static(L, S)
            d2 = B.b2_decide(B.b2_iforest(L, S, ev=ev, seed=seed), th["if_q"])
            for m, f, s in [("AbleNexus-V", d.flag.values, d.score.values),
                            ("B0 Placeholder (current)", b0.flag.values, None),
                            ("B1 Static validation", b1.flag.values, None),
                            ("B2 Isolation Forest", d2.flag.values, d2.score.values)]:
                r = M.detection(y, f, s)
                r.update(kind=kind, value=val, seed=seed, method=m)
                rows.append(r)
            print(kind, val, seed, flush=True)
            pd.DataFrame(rows).to_csv(f"{OUT}/sweeps.csv", index=False)


def scaling():
    rows = []
    for n in [1_000, 10_000, 100_000, 300_000, 1_000_000]:
        L, S = generate(n, seed=7)
        t = time.time()
        P.run(L, S, dict(seed=7))
        dt = time.time() - t
        rows.append(dict(n=n, specs=len(S), seconds=dt, listings_per_s=n / dt))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/scaling.csv", index=False)
        del L, S


if __name__ == "__main__":
    {"sweep": sweep, "scaling": scaling}[sys.argv[1]]()
