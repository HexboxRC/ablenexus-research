"""AbleNexus-V: evidence-graded verification pipeline for AT listings.

Stages
  S1  schema canonicalisation   (fuzzy alias match + dimension-guided assignment)
  S2  value normalisation       (locale-aware number parsing, unit -> canonical, FX)
  S3  hard checks               (completeness, price order, physical bounds,
                                 dimension agreement, cross-field constraints)
  S4  robust univariate stats   (per-subcategory median/MAD on log values)
  S5  conditional consistency   (trimmed log-linear model of each attribute
                                 given the others, per subcategory)
  S6  entity resolution         (blocking on brand+model code; deviation from the
                                 manufacturer's own listing or the block median)
  S7  category-schema agreement (declared subcategory vs best-fitting schema)

The pipeline returns per-listing evidence (booleans and continuous scores);
thresholds are applied in `decide()` so they can be tuned on a validation split
without recomputing the expensive stages.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache

import numpy as np
import pandas as pd

from .schema import (ATTRS, BOUNDS, CONSTRAINTS, FX_PER_USD, PRICE_BOUNDS_USD,
                     REQUIRED_FIELDS, SEED_ALIASES, SUBCATEGORIES, UNITS)

# ---------------------------------------------------------------------------
# S2: number and unit parsing
# ---------------------------------------------------------------------------
_NUM = re.compile(r"[-+]?\d[\d.,  ]*\d|[-+]?\d")
_IND = re.compile(r"^\d{1,2}(,\d{2})*,\d{3}$")
_US = re.compile(r"^\d{1,3}(,\d{3})+$")


_FTIN = re.compile(r"(\d+)\s*'\s*(\d{1,2}(?:\.\d+)?)\s*(?:\"|″|'')")


def parse_number(s: str) -> tuple[float | None, str]:
    """Locale-aware number parse. Returns (value, remainder after the number).
    Feet-inch notation (5'10") is returned in inches with remainder '"'."""
    if s is None:
        return None, ""
    m = _NUM.search(s)
    if not m:
        return None, s
    fi = _FTIN.search(s)
    if fi and fi.start() <= m.start():
        return int(fi.group(1)) * 12 + float(fi.group(2)), '"' + s[fi.end():]
    tok = m.group(0).replace(" ", " ")
    rest = s[m.end():]
    t = tok.replace(" ", "")
    if "," in t and "." in t:
        t = t.replace(",", "") if t.rfind(".") > t.rfind(",") else t.replace(".", "").replace(",", ".")
    elif "," in t:
        if _US.match(t) or _IND.match(t):
            t = t.replace(",", "")
        else:
            t = t.replace(",", ".")
    try:
        return float(t), rest
    except ValueError:
        return None, s


_UNIT_ALT = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
_UNIT_PREFIX = re.compile(r"^\s*-?\s*(" + _UNIT_ALT + r")(?![a-z])", re.I)
_UNIT_RANGE = re.compile(r"^\s*(?:-|–|to|bis|~)\s*\d[\d.,]*\s*-?\s*(" + _UNIT_ALT + r")(?![a-z])", re.I)


def parse_unit(rest: str, unit_field: str) -> str | None:
    """Unit of a parsed number: explicit unit field, else the known unit that
    immediately follows the number (trailing text ignored), else the unit that
    closes a range ("15-20 inches"). '' = unitless, None = unrecognised unit text."""
    u = (unit_field or "").strip().lower().strip(" .:")
    if u:
        return u if u in UNITS else None
    r = (rest or "").lower()
    m = _UNIT_PREFIX.match(r) or _UNIT_RANGE.match(r)
    if m:
        return m.group(1).lower()
    return "" if not re.search(r"[a-z\"'″˝]", r.split("(")[0]) else None


def naive_leading_number(s: str) -> float | None:
    """Port of placeholder-interpreter parseLeadingNumber(): /^-?\\d+(\\.\\d+)?/."""
    m = re.match(r"^-?\d+(\.\d+)?", (s or "").strip())
    return float(m.group(0)) if m else None


_JS_NUM = re.compile(r"^\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\s*$")


def js_number(s: str) -> float:
    """JavaScript Number(string) semantics for price strings (NaN on '1,299')."""
    if s is None:
        return float("nan")
    if s.strip() == "":
        return 0.0
    return float(s) if _JS_NUM.match(s) else float("nan")


def parse_price(s: str) -> float | None:
    v, _ = parse_number(s or "")
    return v


# ---------------------------------------------------------------------------
# S1: key canonicalisation
# ---------------------------------------------------------------------------
_SYN = {"maximum": "max", "highest": "max", "peak": "max", "top": "max", "to": "max",
        "limit": "max", "minimum": "min", "lowest": "min", "from": "min", "wt": "weight",
        "ht": "height", "w": "width", "batt": "battery", "no": "number", "hrs": "hours"}
_STOP = {"of", "the", "per", "typical", "without", "footrests", "between", "armrests",
         "a", "an", "number"}


@lru_cache(maxsize=None)
def norm_key(k: str) -> str:
    k = re.sub(r"[^a-z0-9 ]", " ", (k or "").lower())
    toks = [_SYN.get(t, t) for t in k.split()]
    toks = [t[:-1] if (len(t) > 3 and t.endswith("s") and not t.endswith("ss")) else t
            for t in toks if t and t not in _STOP]
    return " ".join(toks)


_SEED_NORM = {a: [norm_key(x) for x in al] for a, al in SEED_ALIASES.items()}


# words that name a component or a packaging state rather than the product itself
# ("Battery Weight", "Base Weight", "Shipping Weight"): a key carrying one that the
# alias lacks describes a different quantity
_COMPONENT = {"base", "battery", "batterie", "carry", "shipping", "carton", "package", "box", "heaviest",
              "piece", "charger", "voltage", "folded", "seat", "handle", "grip", "wheel", "caster", "tire"}


@lru_cache(maxsize=None)
def key_score(nk: str, attr: str) -> float:
    best = 0.0
    ts = set(nk.split())
    for alias in _SEED_NORM[attr]:
        ta = set(alias.split())
        inter = len(ts & ta)
        j = inter / max(1, len(ts | ta))
        c = inter / max(1, len(ta))          # coverage of the alias by the key
        r = SequenceMatcher(None, nk, alias).ratio()
        pen = 0.3 if (ts - ta) & _COMPONENT else 0.0
        best = max(best, 0.4 * j + 0.3 * c + 0.3 * r - pen)
    return best


@lru_cache(maxsize=None)
def match_key(nk: str, sub: str, fuzzy: bool, min_score: float = 0.62) -> tuple[str | None, float]:
    attrs = SUBCATEGORIES[sub][2]
    if not fuzzy:
        for a in attrs:
            if nk in _SEED_NORM[a]:
                return a, 1.0
        return None, 0.0
    scored = sorted(((key_score(nk, a), a) for a in attrs), reverse=True)
    s, a = scored[0]
    return (a, s) if s >= min_score else (None, s)


@lru_cache(maxsize=None)
def schema_fit(nk: str, sub: str) -> float:
    return max(key_score(nk, a) for a in SUBCATEGORIES[sub][2])


def _magnitude_assign(sp: pd.DataFrame, min_gap: float = np.log(3)) -> None:
    """Resolve same-dimension attribute pairs whose typical magnitudes differ by
    >= 3x (e.g. chair weight vs max user weight) by choosing the assignment whose
    values are closest to the corpus medians. Min/max pairs are never touched,
    so swapped min/max values remain detectable as constraint violations."""
    lv = np.log((sp["num"].astype(float) * sp["factor"].astype(float)).where(lambda x: x > 0))
    conf = (sp["kscore"] >= 0.9) & lv.notna() & sp["attr"].notna()
    med = lv[conf].groupby([sp["sub"][conf], sp["attr"][conf]]).median()
    for sub, (_, _, attrs, _) in SUBCATEGORIES.items():
        bydim: dict[str, list] = {}
        for a in attrs:
            bydim.setdefault(ATTRS[a][0], []).append(a)
        for dim, pair in bydim.items():
            if len(pair) != 2:
                continue
            a1, a2 = pair
            if (sub, a1) not in med or (sub, a2) not in med:
                continue
            m1, m2 = med[(sub, a1)], med[(sub, a2)]
            if abs(m1 - m2) < min_gap:
                continue
            rows = sp[(sp["sub"] == sub) & (sp["attr"].isin(pair)) & lv.notna()]
            cnt = rows.groupby(["listing_id", "attr"]).size().unstack(fill_value=0)
            if a1 not in cnt or a2 not in cnt:
                continue
            lids = cnt.index[(cnt[a1] == 1) & (cnt[a2] == 1)]
            if len(lids) == 0:
                continue
            rows = rows[rows["listing_id"].isin(lids)]
            r1 = rows[rows["attr"] == a1].sort_values("listing_id")
            r2 = rows[rows["attr"] == a2].sort_values("listing_id")
            v1 = lv[r1.index].values
            v2 = lv[r2.index].values
            cur = np.abs(v1 - m1) + np.abs(v2 - m2)
            swp = np.abs(v1 - m2) + np.abs(v2 - m1)
            flip = swp + 0.5 < cur
            if flip.any():
                sp.loc[r1.index[flip], "attr"] = a2
                sp.loc[r2.index[flip], "attr"] = a1


_AUX: dict = {}

# min/max attribute pairs and the key tokens that name the shared quantity
_PAIRS = {}
for _a in ATTRS:
    if _a.startswith("min_") and "max_" + _a[4:] in ATTRS:
        _PAIRS[_a] = ("max_" + _a[4:], set(_a[4:].split("_")))
_RANGE = re.compile(r"^\s*(?:-|–|to|bis|~)\s*(.*)$", re.I)


def _split_ranges(sp: pd.DataFrame) -> pd.DataFrame:
    """Range-aware assignment: a row whose key names a min/max quantity ('Seat Height',
    'Magnification', 'User Height') and whose value is a range ('16-21 in', '2x-22x')
    fills both the min and the max attribute."""
    extra = []
    for i in sp.index:
        a = sp.at[i, "attr"]
        toks = set(sp.at[i, "nk"].split())
        for mn, (mx, stem) in _PAIRS.items():
            if mn not in SUBCATEGORIES[sp.at[i, "sub"]][2] or not stem <= toks:
                continue
            if a not in (None, mn, mx) and isinstance(a, str):
                continue
            v, rest = parse_number(sp.at[i, "raw_value"])
            if v is None:
                continue
            first_unit = parse_unit(rest, sp.at[i, "raw_unit"])
            # strip the first unit token, then look for '- second'
            r2 = _UNIT_PREFIX.sub("", rest.lower(), count=1)
            m = _RANGE.match(r2)
            if not m:
                continue
            v2, rest2 = parse_number(m.group(1))
            if v2 is None:
                continue
            u2 = parse_unit(rest2, sp.at[i, "raw_unit"]) or first_unit
            if u2 and not first_unit:
                first_unit = u2
            sp.at[i, "attr"] = mn
            sp.at[i, "num"], sp.at[i, "unit"] = v, first_unit
            row = sp.loc[i].copy()
            row["attr"], row["num"], row["unit"] = mx, v2, u2
            extra.append(row)
            break
    if extra:
        sp = pd.concat([sp, pd.DataFrame(extra)], ignore_index=True)
    return sp

_GENERIC = set("""wheelchair wheelchairs chair chairs power powerchair electric manual lightweight light
ultra weight folding foldable fold portable transit self propelled propel attendant rollator rolling
walker walking euro style with seat and the by for of a an in inch inches ft feet lbs lb kg capacity
new series standard deluxe premium heavy duty aluminum aluminium steel crutch crutches underarm adult
tall youth pair cane canes long graphite white ramp ramps singlefold multifold shower bath bench
back arms armrests backrest padded magnifier video electronic handheld portable pocket size inch
braille display cells cell refreshable hearing aid aids device devices system dispenser pill
automatic medication black blue grey gray red silver white frosted clear lid""".split())


_CORP = {"inc", "ltd", "llc", "gmbh", "pvt", "co", "company", "corp", "the", "a", "and", "of", "medical",
         "mobility", "healthcare", "health", "technologies", "industries", "products"}


def _name_signature(name: str, manufacturer: str):
    """(significant words, model/variant tokens) of a product name. Model tokens mix
    letters and digits (EX2, Q40, 2FT) or are version numbers (2.0) or parenthesised
    variant labels ((S Receiver)); plain numbers are usually specs (36 lbs) and ignored."""
    n = (name or "").lower()
    variant = set()
    for par in re.findall(r"\(([^)]*)\)", n):
        variant |= {"(" + t + ")" for t in re.findall(r"[a-z0-9]+", par)}
    n = re.sub(r"\([^)]*\)", " ", n)
    variant |= {"v" + v for v in re.findall(r"\b\d+\.\d+\b", n)}
    n = re.sub(r"\b\d+\.\d+\b", " ", n)
    toks = re.findall(r"[a-z0-9]+", n.replace("-", ""))
    brand = set(re.findall(r"[a-z]+", (manufacturer or "").lower()))
    words = {t for t in toks if t.isalpha() and t not in _GENERIC and t not in brand and len(t) > 1}
    model = {t for t in toks if any(c.isdigit() for c in t) and any(c.isalpha() for c in t)}
    return words, frozenset(model | variant)


def _brand_tokens(manufacturer: str, name: str):
    b = set(re.findall(r"[a-z]+", (manufacturer or "").lower())) - _CORP
    return b if b else set(re.findall(r"[a-z]{3,}", (name or "").lower())[:1])


def aux(ev: pd.DataFrame) -> dict:
    """Canonical wide table and parsed spec rows produced by run()."""
    return _AUX[id(ev)]


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
DEFAULT_CFG = dict(fuzzy=True, dim_guided=True, robust_parse=True, constraints=True,
                   univariate=True, conditional=True, entity=True, category=True, bounds=True,
                   iforest=False, seed=0)


def run(L: pd.DataFrame, S: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Compute per-listing evidence. Returns a DataFrame indexed like L."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    ev = pd.DataFrame(index=L["listing_id"].values)
    subs = L.set_index("listing_id")["declared_subcategory"]

    # ---------------- S3a completeness + price ----------------
    miss = np.zeros(len(L), bool)
    for f in REQUIRED_FIELDS:
        if f in L:
            miss |= (L[f].fillna("").astype(str).str.strip() == "").values
    ev["missing"] = miss

    fx = L["currency"].map(FX_PER_USD).values
    if cfg["robust_parse"]:
        pmin = L["price_min"].map(parse_price).astype(float).values / fx
        pmax = L["price_max"].map(parse_price).astype(float).values / fx
    else:
        pmin = L["price_min"].map(js_number).values / fx
        pmax = L["price_max"].map(js_number).values / fx
    # 0.5% tolerance: sellers legitimately round one of the two prices
    ev["price_inverted"] = np.nan_to_num(pmax, nan=np.inf) < 0.995 * np.nan_to_num(pmin, nan=-np.inf)
    ev["price_usd"] = pmin
    pb = np.array([PRICE_BOUNDS_USD[s] for s in L["declared_subcategory"]])
    with np.errstate(invalid="ignore"):
        ev["price_oob"] = (pmin < pb[:, 0]) | (pmin > pb[:, 1]) if cfg["bounds"] else False

    # ---------------- S1/S2 specs ----------------
    sp = S[["listing_id", "raw_key", "raw_value", "raw_unit"]].copy()
    sp["sub"] = subs.reindex(sp["listing_id"]).values
    sp["nk"] = sp["raw_key"].map(norm_key)
    if cfg["robust_parse"]:
        parsed = sp["raw_value"].map(parse_number)
        sp["num"] = [p[0] for p in parsed]
        sp["unit"] = [parse_unit(p[1], u) for p, u in zip(parsed, sp["raw_unit"])]
    else:
        sp["num"] = sp["raw_value"].map(naive_leading_number)
        sp["unit"] = ""
    keys = list(zip(sp["nk"], sp["sub"]))
    m = [match_key(nk, s, cfg["fuzzy"]) for nk, s in keys]
    sp["attr"] = [a for a, _ in m]
    sp["kscore"] = [sc for _, sc in m]
    if cfg["dim_guided"]:
        # collision resolution: two keys in one listing claiming the same attribute
        # -> the better-scoring key keeps it, the other is re-assigned below
        dup = sp["attr"].notna() & sp.duplicated(["listing_id", "attr"], keep=False)
        if dup.any():
            # the better-scoring key keeps the attribute; near-ties (within 0.05) are
            # broken by magnitude: the value closer to the corpus median for that
            # attribute (from confidently matched rows) wins
            if cfg["robust_parse"]:
                pv = sp["raw_value"].map(parse_number)
                pu = [parse_unit(p_[1], u) for p_, u in zip(pv, sp["raw_unit"])]
                fac = [UNITS[u][1] if isinstance(u, str) and u in UNITS else np.nan for u in pu]
                lv = np.log(pd.Series([p_[0] for p_ in pv], index=sp.index, dtype=float) * np.array(fac, dtype=float))
            else:
                lv = pd.Series(np.nan, index=sp.index)
            conf = (sp["kscore"] >= 0.9) & lv.notna()
            med = lv[conf].groupby([sp["sub"][conf], sp["attr"][conf]]).median()
            dist = [abs(lv[i] - med.get((sp.at[i, "sub"], sp.at[i, "attr"]), np.nan)) for i in sp.index[dup]]
            d = sp.loc[dup, ["listing_id", "attr", "kscore"]].assign(dist=np.nan_to_num(dist, nan=9.0))
            d["kround"] = (d["kscore"] / 0.05).round()
            best = d.sort_values(["kround", "dist"], ascending=[False, True]).drop_duplicates(["listing_id", "attr"]).index
            lose = sp.index[dup].difference(best)
            sp.loc[lose, "attr"] = None
    if cfg["dim_guided"] and cfg["robust_parse"]:
        sp = _split_ranges(sp)
    # unrecognised unit text (e.g. 'Ah', 'Volts') -> value left unparsed, except for
    # dimensionless attributes (cell count, compartments) where unit text is irrelevant
    sp["unknown_unit"] = sp["unit"].map(lambda u: not isinstance(u, str))
    sp["unit"] = sp["unit"].map(lambda u: u if isinstance(u, str) else "")
    sp["unit_dim"] = sp["unit"].map(lambda u: UNITS[u][0] if u else None)
    sp["factor"] = sp["unit"].map(lambda u: UNITS[u][1] if u else 1.0)
    is_count = sp["attr"].map(lambda a: isinstance(a, str) and ATTRS[a][0] == "count")
    sp.loc[sp["unknown_unit"] & ~is_count, "num"] = np.nan

    if cfg["dim_guided"]:
        # assign unmatched keys by elimination on physical dimension
        um = sp["attr"].isna() & sp["num"].notna()
        if um.any():
            taken = sp.dropna(subset=["attr"]).groupby("listing_id")["attr"].agg(set)
            prop = {}
            for i, row in sp[um].iterrows():
                have = taken.get(row.listing_id, set())
                dim = row.unit_dim if row.unit_dim else "count"
                cands = [a for a in SUBCATEGORIES[row["sub"]][2]
                         if ATTRS[a][0] == dim and a not in have]
                if len(cands) == 1:
                    prop.setdefault((row.listing_id, cands[0]), []).append(i)
            # elimination is only sound when exactly one unmatched row competes for the
            # free attribute; several candidates (e.g. 'runtime' and 'charging time') -> none
            for (lid, a), rows in prop.items():
                if len(rows) == 1:
                    sp.at[rows[0], "attr"] = a
    if cfg["dim_guided"]:
        _magnitude_assign(sp)
    sp["attr_dim"] = sp["attr"].map(lambda a: ATTRS[a][0] if isinstance(a, str) else None)
    has_unit = sp["unit_dim"].notna()
    mism = has_unit & sp["attr"].notna() & (sp["unit_dim"] != sp["attr_dim"])
    if cfg["dim_guided"]:
        # a dimension clash on a partial (fuzzy) key match is evidence that the key was
        # mis-mapped (e.g. 'Battery Weight' -> battery capacity), not that the value is wrong
        weak = mism & (sp["kscore"] < 0.9)
        sp.loc[weak, "attr"] = None
        sp.loc[weak, "attr_dim"] = None
        mism = mism & ~weak
    sp["dim_mismatch"] = mism
    sp["value"] = np.where(sp["dim_mismatch"], np.nan, sp["num"].astype(float) * sp["factor"].astype(float))
    ev["dim_mismatch"] = sp.groupby("listing_id")["dim_mismatch"].any().reindex(ev.index, fill_value=False)
    ev["unmapped_frac"] = sp["attr"].isna().groupby(sp["listing_id"]).mean().reindex(ev.index, fill_value=0)

    # canonical wide table
    good = sp.dropna(subset=["attr", "value"])
    W = good.drop_duplicates(["listing_id", "attr"]).pivot(index="listing_id", columns="attr", values="value")
    W = W.reindex(ev.index)
    W["price_usd"] = ev["price_usd"]
    # side data kept outside DataFrame.attrs (pandas deep-copies attrs on every op)
    _AUX[id(ev)] = {"wide": W, "specs": sp}
    while len(_AUX) > 8:
        _AUX.pop(next(iter(_AUX)))

    # ---------------- S3b bounds + constraints ----------------
    oob = np.zeros(len(ev), bool)
    viol = np.zeros(len(ev), bool)
    sub_arr = subs.reindex(ev.index).values
    for sub in SUBCATEGORIES:
        idx = np.where(sub_arr == sub)[0]
        if len(idx) == 0:
            continue
        Ws = W.iloc[idx]
        if cfg["bounds"]:
            for a, (lo, hi) in BOUNDS[sub].items():
                if a in Ws:
                    x = Ws[a].values
                    with np.errstate(invalid="ignore"):
                        oob[idx] |= (x < lo) | (x > hi)
        if cfg["constraints"] and sub in CONSTRAINTS:
            recs = Ws.to_dict("records")
            for j, r in enumerate(recs):
                r = {k: v for k, v in r.items() if v == v}
                for _, fn in CONSTRAINTS[sub]:
                    if not fn(r):
                        viol[idx[j]] = True
    ev["out_of_bounds"] = oob
    ev["constraint_violation"] = viol

    # ---------------- S4/S5 statistics ----------------
    zu = np.zeros(len(ev))
    zc = np.zeros(len(ev))
    for sub in SUBCATEGORIES:
        idx = np.where(sub_arr == sub)[0]
        if len(idx) < 30:
            continue
        cols = [a for a in SUBCATEGORIES[sub][2] if a in W] + ["price_usd"]
        X = W.iloc[idx][cols].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            LX = np.log(X.where(X > 0))
        if cfg["univariate"]:
            med = LX.median()
            mad = (LX - med).abs().median() * 1.4826
            mad = mad.where(mad > 1e-3, 1e-3)
            Z = ((LX - med).abs() / mad).fillna(0)
            # discrete design attributes (cell count, segments, ...) are multimodal
            # by design; they are validated by bounds/constraints only
            Z[[c for c in cols if c in ATTRS and ATTRS[c][0] == "count"]] = 0
            zu[idx] = Z.max(axis=1).values
        if cfg["conditional"] and len(cols) >= 2:
            Li = LX.fillna(LX.median())
            ok_rows = LX.notna()
            Zc = np.zeros((len(idx), len(cols)))
            for t_i, t in enumerate(cols):
                if t in ATTRS and ATTRS[t][0] == "count":
                    continue
                y = Li[t].values
                Xp = np.column_stack([np.ones(len(idx))] + [Li[c].values for c in cols if c != t])
                keep = ok_rows[t].values.copy()
                for _ in range(3):  # trimmed least squares
                    beta, *_ = np.linalg.lstsq(Xp[keep], y[keep], rcond=None)
                    res = y - Xp @ beta
                    s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
                    s = max(s, 1e-3)
                    keep = ok_rows[t].values & (np.abs(res) < 3 * s)
                Zc[:, t_i] = np.where(ok_rows[t].values, np.abs(res) / s, 0)
            zc[idx] = Zc.max(axis=1)
    ev["z_uni"] = zu
    ev["z_cond"] = zc

    # ---------------- S6 entity resolution ----------------
    er_dev = np.zeros(len(ev))
    if cfg["entity"]:
        brand = L["manufacturer"].fillna("").str.lower().str.extract(r"^([a-z]+)")[0].fillna("")
        brand = brand.where(brand != "", L["name"].str.lower().str.extract(r"([a-z]{3,})")[0])
        code = L["name"].str.upper().str.extract(r"\b([A-Z]{2})-?(\d{3})\b")
        block = (brand.fillna("") + "|" + code[0].fillna("") + code[1].fillna("")).values
        ev["block"] = block
        is_anchor = (L["seller_type"] == "manufacturer").values
        blk = pd.Series(block, index=ev.index)
        sizes = blk.map(blk.value_counts())
        multi = np.where((sizes >= 2).values & (code[0].notna().values))[0]
        cols = [c for c in W.columns]
        LW = np.log(W.where(W > 0))
        sub_blk = pd.DataFrame({"b": block[multi], "i": multi})
        sub_medians = LW.assign(_s=sub_arr).groupby("_s").median().stack().to_dict()
        for b, g in sub_blk.groupby("b"):
            ii = g["i"].values
            V = LW.iloc[ii].values  # rows x cols
            anchors = ii[is_anchor[ii]]
            ref = np.nanmedian(V, axis=0)                 # robust block consensus
            rows = ii
            Vc = LW.iloc[rows].values
            D = np.abs(Vc - ref)
            # price varies legitimately across sellers/regions: scale its tolerance
            pc = cols.index("price_usd")
            D[:, pc] = D[:, pc] / 4.0
            if len(ii) == 2:
                # two listings disagree: attribute the disagreement to the member that
                # is further from its subcategory's typical value on that attribute;
                # the manufacturer's own listing is trusted on near-ties
                Dm = np.where(np.isnan(D[0]), -np.inf, D[0])
                j = int(np.argmax(Dm)) if np.isfinite(Dm.max()) else None
                if j is not None:
                    col_med = sub_medians.get((sub_arr[ii[0]], cols[j]))
                    far = np.abs(V[:, j] - col_med) if col_med is not None else np.array([np.nan, np.nan])
                    if np.all(np.isfinite(far)) and abs(far[0] - far[1]) > 0.1:
                        innocent = int(np.argmin(far))
                    elif len(anchors) == 1:
                        innocent = int(np.where(ii == anchors[0])[0][0])
                    else:
                        innocent = None
                    if innocent is not None:
                        D[innocent, :] = 0.0
            er_dev[rows] = np.nan_to_num(np.nanmax(np.where(np.isnan(D), -np.inf, D), axis=1),
                                         nan=0, neginf=0)
        # fallback for names without a model code (common on real retail pages):
        # pairwise matching of significant name tokens within a brand; numeric tokens
        # (sizes, versions) must agree when both names carry them. Pairwise (not
        # transitive) so that a vague listing cannot merge distinct variants.
        nocode = np.where(code[0].isna().values)[0]
        pairs = []
        if len(nocode) > 0:
            has_code = code[0].notna().values
            names, mans = L["name"].values, L["manufacturer"].values
            cand = np.concatenate([nocode, np.where(has_code)[0]])
            sig = {i: _name_signature(names[i], mans[i]) for i in cand}
            btok = {i: _brand_tokens(mans[i], names[i]) for i in cand}
            by_sub = pd.Series(cand).groupby(sub_arr[cand]).agg(list).to_dict()
            seen = set()
            for i in nocode:                              # every pair involves a code-less name
                for j in by_sub.get(sub_arr[i], []):
                    if j == i or (j, i) in seen or not (btok[i] & btok[j]):
                        continue
                    seen.add((i, j))
                    (wi, ni), (wj, nj) = sig[i], sig[j]
                    if not wi or not wj or (ni and nj and ni != nj):
                        continue
                    if len(wi & wj) / min(len(wi), len(wj)) < 0.67:
                        continue
                    pairs.append((i, j))
            # a listing matched to two partners that do not match each other (e.g. a
            # generic 'Singlefold Ramp' vs the 2-ft and 8-ft variants) is variant-ambiguous:
            # disagreements on its pairs are attributed to it
            pset = {(min(a, b), max(a, b)) for a, b in pairs}
            nbr: dict = {}
            for a, b in pairs:
                nbr.setdefault(a, set()).add(b); nbr.setdefault(b, set()).add(a)
            ambiguous = {i for i, nb in nbr.items() if len(nb) >= 2 and
                         any((min(x, y), max(x, y)) not in pset for x in nb for y in nb if x < y)}
            for i, j in pairs:
                V = LW.iloc[[i, j]].values
                D = np.abs(V[0] - V[1])
                D[cols.index("price_usd")] /= 4.0
                Dm = np.where(np.isnan(D), -np.inf, D)
                if not np.isfinite(Dm.max()):
                    continue
                k = int(np.argmax(Dm))
                col_med = sub_medians.get((sub_arr[i], cols[k]))
                far = np.abs(V[:, k] - col_med) if col_med is not None else np.array([np.nan, np.nan])
                if (i in ambiguous) != (j in ambiguous):
                    blamed = i if i in ambiguous else j
                elif np.all(np.isfinite(far)) and abs(far[0] - far[1]) > 0.1:
                    blamed = (i, j)[int(np.argmax(far))]
                elif is_anchor[i] != is_anchor[j]:
                    blamed = j if is_anchor[i] else i
                else:
                    blamed = None
                for t in ((blamed,) if blamed is not None else (i, j)):
                    er_dev[t] = max(er_dev[t], Dm[k])
        _AUX[id(ev)]["name_pairs"] = pairs
    ev["er_dev"] = er_dev

    # ---------------- S8 multivariate anomaly (Isolation Forest) ----------------
    ifs = np.zeros(len(ev))
    if cfg.get("iforest", True):
        from sklearn.ensemble import IsolationForest
        for sub in SUBCATEGORIES:
            idx = np.where(sub_arr == sub)[0]
            if len(idx) < 30:
                continue
            cols_s = [a for a in SUBCATEGORIES[sub][2] if a in W] + ["price_usd"]
            X = W.iloc[idx][cols_s].astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                X = np.log(X.where(X > 0))
            X = X.fillna(X.median()).fillna(0).values
            f = IsolationForest(n_estimators=200, random_state=cfg.get("seed", 0), n_jobs=-1).fit(X)
            ifs[idx] = pd.Series(-f.score_samples(X)).rank(pct=True).values
    ev["if_rank"] = ifs

    # ---------------- S7 category agreement ----------------
    if cfg["category"]:
        keys = list(zip(sp["nk"], sp["sub"]))
        fit = sp.assign(dec=[schema_fit(nk, s) for nk, s in keys])
        alt = np.array([max(schema_fit(nk, o) for o in SUBCATEGORIES
                            if SUBCATEGORIES[o][0] != SUBCATEGORIES[s][0]) for nk, s in keys])
        fit["alt"] = alt
        # only keys that name a schema attribute somewhere are informative about the
        # category; generic rows (depth, width, warranty-like) are ignored
        fit = fit[np.maximum(fit["dec"], fit["alt"]) >= 0.62]
        g = fit.groupby("listing_id")[["dec", "alt"]].mean().reindex(ev.index)
        ev["cat_margin"] = (g["alt"] - g["dec"]).fillna(0).values
    else:
        ev["cat_margin"] = -1.0
    return ev


# ---------------------------------------------------------------------------
# decision layer
# ---------------------------------------------------------------------------
DEFAULT_THRESH = dict(tau_u=4.0, tau_c=4.0, delta=0.15, cat=0.15, q_if=0.97)

HARD = ["missing", "price_inverted", "price_oob", "out_of_bounds", "constraint_violation",
        "dim_mismatch"]


def decide(ev: pd.DataFrame, th: dict | None = None, use: dict | None = None) -> pd.DataFrame:
    th = {**DEFAULT_THRESH, **(th or {})}
    use = use or {}
    hard = np.zeros(len(ev), bool)
    for h in HARD:
        if use.get(h, True):
            hard |= ev[h].values.astype(bool)
    r_u = ev["z_uni"].values / th["tau_u"] if use.get("univariate", True) else 0 * hard
    r_c = ev["z_cond"].values / th["tau_c"] if use.get("conditional", True) else 0 * hard
    r_e = ev["er_dev"].values / np.log1p(th["delta"]) if use.get("entity", True) else 0 * hard
    r_k = (ev["cat_margin"].values / th["cat"]) if use.get("category", True) else 0 * hard
    r_i = ev["if_rank"].values / th["q_if"] if use.get("iforest", True) else 0 * hard
    score = np.maximum.reduce([hard * 10.0, r_u, r_c, r_e, np.clip(r_k, 0, None), r_i])
    out = pd.DataFrame({"flag": score >= 1.0, "score": score}, index=ev.index)
    # evidence-graded recommendation (AbleNexus Level 0/1 semantics)
    out["recommended_level"] = np.where(out["flag"], 0, 1)
    out["confidence"] = 1.0 / (1.0 + score)
    return out
