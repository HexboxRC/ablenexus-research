"""Baselines.

B0  Placeholder: a faithful port of the data checks in AbleNexus'
    src/lib/ai/placeholder-interpreter.ts (listing-completeness criteria and the
    price-inversion blocker, using JavaScript Number() semantics). The two
    policy gates (>=4 specs, evidence document attached) are excluded because
    they are not data-quality checks; including them would only add false
    positives to B0.
B1  Static validation (Deequ-style declarative checks): B0 + locale-aware
    parsing, exact seed-alias key matching, unit normalisation, dimension check,
    physical and price bounds.
B2  Isolation Forest: B1's hard checks + an Isolation Forest per subcategory
    on the canonicalised log-feature vector produced by AbleNexus-V's S1/S2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import pipeline as P
from .schema import SUBCATEGORIES


def b0_placeholder(L: pd.DataFrame) -> pd.DataFrame:
    def empty(c):
        return L[c].fillna("").astype(str).str.strip() == ""
    c1 = ~(empty("name") | empty("manufacturer") | empty("category") | empty("intended_use"))
    c2 = ~(empty("intended_users") | empty("country"))
    mn = L["price_min"].map(P.js_number)
    mx = L["price_max"].map(P.js_number)
    inv = (~empty("price_min")) & (~empty("price_max")) & mn.notna() & mx.notna() & (mx < mn)
    flag = (~c1) | (~c2) | inv
    return pd.DataFrame({"flag": flag.values, "score": flag.values.astype(float)},
                        index=L["listing_id"].values)


def b1_static(L: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    ev = P.run(L, S, dict(fuzzy=False, dim_guided=False, constraints=False, univariate=False,
                          conditional=False, entity=False, category=False))
    hard = np.zeros(len(ev), bool)
    for h in P.HARD:
        hard |= ev[h].values.astype(bool)
    return pd.DataFrame({"flag": hard, "score": hard.astype(float)}, index=ev.index)


def b2_iforest(L: pd.DataFrame, S: pd.DataFrame, ev: pd.DataFrame | None = None,
               seed: int = 0) -> pd.DataFrame:
    """Returns hard flags and a continuous IF anomaly score in [0, 1] (rank-normalised
    within subcategory). The flag threshold on the score is chosen on validation."""
    if ev is None:
        ev = P.run(L, S, dict(constraints=False, univariate=False, conditional=False,
                              entity=False, category=False))
    W = P.aux(ev)["wide"]
    hard = np.zeros(len(ev), bool)
    for h in P.HARD:
        if h != "constraint_violation":
            hard |= ev[h].values.astype(bool)
    score = np.zeros(len(ev))
    subs = L.set_index("listing_id")["declared_subcategory"].reindex(ev.index).values
    for sub in SUBCATEGORIES:
        idx = np.where(subs == sub)[0]
        if len(idx) < 30:
            continue
        cols = [a for a in SUBCATEGORIES[sub][2] if a in W] + ["price_usd"]
        X = W.iloc[idx][cols].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            X = np.log(X.where(X > 0))
        X = X.fillna(X.median()).fillna(0).values
        f = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1)
        f.fit(X)
        s = -f.score_samples(X)  # higher = more anomalous
        score[idx] = pd.Series(s).rank(pct=True).values
    return pd.DataFrame({"hard": hard, "if_score": score}, index=ev.index)


def b2_decide(raw: pd.DataFrame, q: float) -> pd.DataFrame:
    flag = raw["hard"].values | (raw["if_score"].values >= q)
    score = np.maximum(raw["hard"].values * 2.0, raw["if_score"].values)
    return pd.DataFrame({"flag": flag, "score": score}, index=raw.index)
