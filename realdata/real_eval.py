"""Real-world evaluation of AbleNexus-V with thresholds frozen from the simulation study.

R1  normalisation fidelity against hand-annotated gold attributes and values;
R2  audit: flags on the unmodified corpus compared with the hand audit;
R3  semi-synthetic: the ten defect classes injected into real, audit-clean listings.
Statistics (S4/S5) need a catalogue; we report two settings: real listings alone, and
real listings scored against a simulated reference catalogue (REF_N listings).
"""
from __future__ import annotations

import json
import re
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, "..")
from atsim import baselines as B, metrics as M, pipeline as P  # noqa: E402
from atsim.generate import generate  # noqa: E402
from atsim.schema import ATTRS, BOUNDS, CONSTRAINTS, SUBCATEGORIES  # noqa: E402
from audit_labels import AUDIT, ENTITY, audit_label  # noqa: E402

warnings.filterwarnings("ignore")
TH = json.load(open("../results/thresholds.json"))
THF = TH["abl"]["full"]
REF_N = 20_000
OUT = "../results/real"


def load():
    L = pd.read_csv("real_listings.csv", keep_default_na=False)
    S = pd.read_csv("real_specs_gold.csv", keep_default_na=False)
    L["entity_id"] = L["listing_id"].map(ENTITY)
    L["audit"] = L["listing_id"].map(lambda i: audit_label(i)[0])
    return L, S


def with_reference(L, S, seed=200):
    """Append a simulated reference catalogue (ids offset) so S4/S5 have statistics."""
    Lr, Sr = generate(REF_N, seed=seed)
    off = 1_000_000
    Lr = Lr.assign(listing_id=Lr["listing_id"] + off, is_ref=True)
    Sr = Sr.assign(listing_id=Sr["listing_id"] + off)
    cols = ["listing_id", "name", "manufacturer", "seller_type", "country", "currency", "price_min", "price_max",
            "category", "declared_subcategory", "intended_use", "intended_users"]
    LL = pd.concat([L.assign(is_ref=False)[cols + ["is_ref"]], Lr[cols + ["is_ref"]]], ignore_index=True)
    SS = pd.concat([S[["listing_id", "raw_key", "raw_value", "raw_unit"]],
                    Sr[["listing_id", "raw_key", "raw_value", "raw_unit"]]], ignore_index=True)
    return LL, SS


def run_methods(L, S, ref=True, seed=0):
    """Return dict method -> (flag, score, evidence-or-None) for the REAL listings only."""
    real_ids = L["listing_id"].values
    LL, SS = with_reference(L, S) if ref else (L, S)
    LL = LL.reset_index(drop=True)
    # pipeline indexes positionally by listing_id order; remap ids to 0..n-1
    idmap = {v: i for i, v in enumerate(LL["listing_id"])}
    LL = LL.assign(listing_id=LL["listing_id"].map(idmap))
    SS = SS.assign(listing_id=SS["listing_id"].map(idmap)).sort_values("listing_id", kind="stable").reset_index(drop=True)
    pos = np.array([idmap[v] for v in real_ids])
    res = {}
    ev = P.run(LL, SS, dict(seed=seed))
    d = P.decide(ev, THF)
    res["AbleNexus-V"] = (d.flag.values[pos], d.score.values[pos], ev.iloc[pos], P.aux(ev))
    dn = P.decide(ev, TH["abl"]["-entity"], dict(entity=False))
    res["AbleNexus-V w/o S6"] = (dn.flag.values[pos], dn.score.values[pos], None, None)
    b0 = B.b0_placeholder(LL)
    res["B0 Placeholder (current)"] = (b0.flag.values[pos], b0.score.values[pos], None, None)
    b1 = B.b1_static(LL, SS)
    res["B1 Static validation"] = (b1.flag.values[pos], b1.score.values[pos], None, None)
    raw = B.b2_iforest(LL, SS, ev=ev, seed=seed)
    d2 = B.b2_decide(raw, TH["if_q"])
    res["B2 Isolation Forest"] = (d2.flag.values[pos], d2.score.values[pos], None, None)
    return res, pos


# ------------------------------------------------------------------ R1
def r1(L, S):
    rows = []
    for label, cfg in [("AbleNexus-V", {}), ("exact seed aliases", dict(fuzzy=False, dim_guided=False)),
                       ("naive number parse", dict(robust_parse=False))]:
        ev = P.run(L, S[["listing_id", "raw_key", "raw_value", "raw_unit"]], dict(cfg, univariate=False,
                   conditional=False, entity=False, category=False))
        sp = P.aux(ev)["specs"].iloc[:len(S)]
        gold_attr = S["gold_attr"].values
        pred = sp["attr"].values
        schema = gold_attr != "other"
        ok_row = np.array([(p in g.split("|")) if isinstance(p, str) else False for p, g in zip(pred, gold_attr)])
        false_map = (~schema) & pd.notna(pred)
        # attribute-level value recovery
        W = P.aux(ev)["wide"]
        need, got, wrong = 0, 0, 0
        for lid, g in S[schema].groupby("listing_id"):
            acc = {}
            for gv in g["gold_values"]:
                for a, vals in json.loads(gv).items():
                    acc.setdefault(a, []).extend(vals)
            for a, vals in acc.items():
                need += 1
                v = W.at[lid, a] if a in W.columns else np.nan
                if vals and v == v and any(abs(v / x - 1) < 0.02 for x in vals if x):
                    got += 1
                elif v == v:
                    wrong += 1
        rows.append(dict(method=label, row_key_acc=ok_row[schema].mean(), false_mapping_rate=false_map[~schema].mean(),
                         attr_value_recall=got / need, attr_value_wrong=wrong / need, n_schema_rows=int(schema.sum()),
                         n_other_rows=int((~schema).sum()), n_attr=need))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ R2
def r2(L, S):
    out, flags = [], {}
    for ref in (False, True):
        res, _ = run_methods(L, S, ref=ref)
        for m, (f, s, ev, aux) in res.items():
            lab = L["audit"].values
            row = dict(method=m, reference=ref, flagged=int(f.sum()))
            for c in ["DEFECT", "DEFECT_OOS", "CONFLICT", "CLEAN"]:
                row[f"flag_{c}"] = int(f[lab == c].sum()); row[f"n_{c}"] = int((lab == c).sum())
            out.append(row)
            flags[(m, ref)] = f
            if m == "AbleNexus-V":
                th = THF
                hard = np.zeros(len(ev), bool)
                for h in P.HARD:
                    hard |= ev[h].values.astype(bool)
                R = pd.DataFrame({"hard": hard * 10.0, "uni": ev.z_uni.values / th["tau_u"],
                                  "cond": ev.z_cond.values / th["tau_c"],
                                  "er": ev.er_dev.values / np.log1p(th["delta"]),
                                  "cat": ev.cat_margin.values / th["cat"]})
                which = [",".join(h for h in P.HARD if ev[h].values[i]) for i in range(len(ev))]
                det = L[["listing_id", "name", "seller", "declared_subcategory", "audit"]].copy()
                det["flag"] = f; det["score"] = s; det["reason"] = R.idxmax(axis=1).values; det["hard_checks"] = which
                det["z_uni"] = ev.z_uni.values; det["z_cond"] = ev.z_cond.values; det["er_dev"] = ev.er_dev.values
                det.to_csv(f"{OUT}/audit_flags_ref{int(ref)}.csv", index=False)
    return pd.DataFrame(out)


if __name__ == "__main__":
    import os
    os.makedirs(OUT, exist_ok=True)
    L, S = load()
    t1 = r1(L, S); t1.to_csv(f"{OUT}/r1_normalisation.csv", index=False); print(t1.round(3).to_string())
    t2 = r2(L, S); t2.to_csv(f"{OUT}/r2_audit.csv", index=False); print(t2.to_string())
