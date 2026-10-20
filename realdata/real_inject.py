"""R3: semi-synthetic evaluation on real listings.

The ten defect classes of the simulator are injected, at the string level, into real
listings that the hand audit found free of schema-attribute errors (CLEAN or DEFECT_OOS).
Each replicate injects one defect into 20% of the base listings of one split; the
remaining base listings are negatives. Real DEFECT/CONFLICT listings stay in the corpus
(as entity partners) but are excluded from scoring. Thresholds are frozen from the
simulation study; statistics use the real corpus alone.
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
from atsim.schema import ATTRS, BOUNDS, SUBCATEGORIES  # noqa: E402
import real_eval as R  # noqa: E402

warnings.filterwarnings("ignore")
DEFECTS = ["missing_required", "price_inversion", "unit_mislabel", "decimal_shift", "implausible_value",
           "internal_inconsistency", "category_mismatch", "price_misrepresentation", "exaggerated_claim",
           "cross_listing_conflict"]
PERF = {"battery_life", "range", "max_speed", "max_user_weight", "load_capacity", "max_gain", "max_magnification"}
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
SWAP = [(r"\blbs?\b\.?", "kg"), (r"\bkgs?\b", "lbs"), (r"\binch(?:es)?\b\.?|\bin\b\.?|\"|″|˝|''", " cm"),
        (r"\bcms?\b", " in"), (r"\bmm\b", " in")]


def fmt(x, like):
    d = len(like.split(".")[1]) if "." in like else 0
    return f"{x:.{max(d, 1 if x < 10 else 0)}f}"


def scale_first(text, f):
    m = NUM.search(text)
    if not m:
        return None
    old = m.group(0)
    v = float(old.replace(",", ""))
    return text[:m.start()] + fmt(v * f, old) + text[m.end():]


def set_first(text, new):
    m = NUM.search(text)
    return None if not m else text[:m.start()] + fmt(new, m.group(0)) + text[m.end():]


def gold_rows(S, lid):
    g = S[(S.listing_id == lid) & (S.gold_attr != "other")]
    out = []
    for i, r in g.iterrows():
        gv = json.loads(r.gold_values)
        for a, vals in gv.items():
            if vals and "|" not in r.gold_attr:
                out.append((i, a, vals[0]))
    return out


def inject(L, S, lid, kind, rng, partners):
    """Mutate copies of L, S in place for listing lid. Returns True if applied."""
    li = L.index[L.listing_id == lid][0]
    sub = L.at[li, "declared_subcategory"]
    rows = gold_rows(S, lid)
    if kind == "missing_required":
        L.at[li, "manufacturer"] = ""
        return True
    if kind in ("price_inversion", "price_misrepresentation"):
        p = L.at[li, "price_min"]
        if not p or not NUM.search(p):
            return False
        if kind == "price_inversion":
            L.at[li, "price_max"] = scale_first(p, rng.uniform(0.6, 0.9))
        else:
            f = rng.uniform(3, 8) if rng.random() < 0.6 else rng.uniform(0.12, 0.33)
            L.at[li, "price_min"] = scale_first(p, f)
            L.at[li, "price_max"] = scale_first(L.at[li, "price_max"] or p, f)
        return True
    if kind == "category_mismatch":
        cat = SUBCATEGORIES[sub][0]
        others = [s for s in SUBCATEGORIES if SUBCATEGORIES[s][0] != cat]
        new = others[rng.integers(len(others))]
        L.at[li, "declared_subcategory"] = new
        L.at[li, "category"] = SUBCATEGORIES[new][0]
        return True
    if not rows:
        return False
    if kind == "unit_mislabel":
        cand = [(i, a) for i, a, _ in rows if ATTRS[a][0] in ("mass", "length")]
        rng.shuffle(cand)
        for i, a in cand:
            t = S.at[i, "raw_value"]
            m = NUM.search(t)
            tail = t[m.end():] if m else ""
            for pat, rep in SWAP:
                mm = re.match(r"\s*(" + pat + ")", tail, re.I)
                if mm:
                    S.at[i, "raw_value"] = t[:m.end()] + " " + rep.strip() + tail[mm.end():]
                    return True
        return False
    if kind == "decimal_shift":
        i, a, _ = rows[rng.integers(len(rows))]
        if ATTRS[a][0] == "count":
            return False
        S.at[i, "raw_value"] = scale_first(S.at[i, "raw_value"], 10.0 if rng.random() < 0.5 else 0.1)
        return True
    if kind == "implausible_value":
        cand = [(i, a, g) for i, a, g in rows if a in BOUNDS[sub]]
        if not cand:
            return False
        i, a, g = cand[rng.integers(len(cand))]
        lo, hi = BOUNDS[sub][a]
        target = hi * rng.uniform(1.5, 5) if rng.random() < 0.6 else lo / rng.uniform(1.5, 5)
        S.at[i, "raw_value"] = scale_first(S.at[i, "raw_value"], target / g)
        return True
    if kind == "exaggerated_claim":
        cand = [(i, a, g) for i, a, g in rows if a in PERF and a in BOUNDS[sub]]
        if not cand:
            return False
        i, a, g = cand[rng.integers(len(cand))]
        f = min(rng.uniform(1.6, 2.5), 0.98 * BOUNDS[sub][a][1] / g)
        if f < 1.3:
            return False
        S.at[i, "raw_value"] = scale_first(S.at[i, "raw_value"], f)
        return True
    if kind == "cross_listing_conflict":
        if not partners.get(lid):
            return False
        cand = [(i, a, g) for i, a, g in rows if ATTRS[a][0] != "count"]
        if not cand:
            return False
        i, a, g = cand[rng.integers(len(cand))]
        f = rng.uniform(1.3, 2.0)
        S.at[i, "raw_value"] = scale_first(S.at[i, "raw_value"], f if rng.random() < 0.5 else 1 / f)
        return True
    if kind == "internal_inconsistency":
        by = {a: (i, g) for i, a, g in rows}
        # range rows (min|max in one cell): reverse the two numbers
        rr = S[(S.listing_id == lid) & S.gold_attr.str.contains(r"\|")]
        if len(rr):
            i = rr.index[0]
            t = S.at[i, "raw_value"]
            nums = list(NUM.finditer(t))
            if len(nums) >= 2 and float(nums[0].group(0).replace(",", "")) < float(nums[1].group(0).replace(",", "")):
                a0, a1 = nums[0], nums[1]
                S.at[i, "raw_value"] = t[:a0.start()] + a1.group(0) + t[a0.end():a1.start()] + a0.group(0) + t[a1.end():]
                return True
        if sub == "manual_wheelchair" and "weight" in by and "max_user_weight" in by:
            i, g = by["max_user_weight"]
            S.at[i, "raw_value"] = scale_first(S.at[i, "raw_value"], by["weight"][1] * rng.uniform(1.5, 2.8) / g)
            return True
        if sub == "hearing_aid" and "max_gain" in by and "max_output" in by:
            i, g = by["max_gain"]
            S.at[i, "raw_value"] = set_first(S.at[i, "raw_value"], by["max_output"][1] + rng.uniform(1, 10))
            return True
        if sub == "portable_ramp" and "length" in by and "max_rise" in by:
            i, g = by["max_rise"]
            S.at[i, "raw_value"] = scale_first(S.at[i, "raw_value"], by["length"][1] * rng.uniform(0.4, 0.7) / g)
            return True
        if sub == "medication_dispenser" and "alarms_per_day" in by and "compartments" in by:
            i, g = by["alarms_per_day"]
            S.at[i, "raw_value"] = set_first(S.at[i, "raw_value"], by["compartments"][1] + rng.integers(1, 5))
            return True
        if sub == "power_wheelchair" and "range" in by and "battery_capacity" in by:
            i, g = by["range"]
            S.at[i, "raw_value"] = scale_first(S.at[i, "raw_value"], by["battery_capacity"][1] / rng.uniform(6, 11) / g)
            return True
        return False
    raise ValueError(kind)


def run(split, reps=200, frac=0.2, seed=0):
    L0, S0 = R.load()
    sp = pd.read_csv("split.csv")
    L0 = L0.merge(sp[["listing_id", "split"]])
    base = L0[(L0.split == split) & L0.audit.isin(["CLEAN", "DEFECT_OOS"])].listing_id.values
    ent = L0.set_index("listing_id")["entity_id"]
    partners = {i: [j for j in L0.listing_id if j != i and ent[j] == ent[i]] for i in L0.listing_id}
    rng = np.random.default_rng(seed)
    rows, per = [], {d: [0, 0] for d in DEFECTS}
    per_m = {}
    for r in range(reps):
        L, S = L0.copy(), S0.copy()
        k = max(1, int(round(frac * len(base))))
        chosen = rng.choice(base, k, replace=False)
        truth = {}
        for lid in chosen:
            order = list(rng.permutation(DEFECTS))
            for kind in order:
                if inject(L, S, lid, kind, rng, partners):
                    truth[lid] = kind
                    break
        res, pos = R.run_methods(L.drop(columns=["split"]), S, ref=False, seed=r)
        mask = np.isin(L.listing_id.values, base)
        y = np.array([lid in truth for lid in L.listing_id.values])
        for m, (f, s, _, _) in res.items():
            d = M.detection(y[mask], f[mask], s[mask])
            d.update(method=m, rep=r)
            rows.append(d)
            for lid, kind in truth.items():
                j = int(np.where(L.listing_id.values == lid)[0][0])
                per_m.setdefault((m, kind), [0, 0])
                per_m[(m, kind)][0] += int(f[j]); per_m[(m, kind)][1] += 1
    df = pd.DataFrame(rows)
    pdr = pd.DataFrame([dict(method=m, defect=k, recall=a / b, n=b) for (m, k), (a, b) in per_m.items()])
    return df, pdr


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    df, pdr = run(split, reps)
    df.to_csv(f"{R.OUT}/r3_{split}.csv", index=False)
    pdr.to_csv(f"{R.OUT}/r3_{split}_per_defect.csv", index=False)
    print(df.groupby("method")[["precision", "recall", "f1", "fpr", "auroc", "leak"]].agg(["mean", "std"]).round(3).to_string())
    print(pdr.pivot(index="defect", columns="method", values="recall").round(2).to_string())
