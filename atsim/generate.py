"""Synthetic assistive-technology (AT) listing corpus with ground-truth defects.

Pipeline of the generator
  1. sample product ENTITIES per subcategory from correlated, physically
     grounded distributions (canonical SI-style units, USD price);
  2. emit 1..4 LISTINGS per entity (manufacturer + resellers) with naming,
     currency, locale, unit-system and key-alias heterogeneity;
  3. inject DEFECTS into a fraction of listings, recording ground truth.

All brands, product names and values are fictional.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import (ATTRS, EXTRA_ALIASES, FX_PER_USD, SEED_ALIASES, SUBCATEGORIES,
                     BOUNDS, CONSTRAINTS)

DEFECT_TYPES = [
    "missing_required", "price_inversion", "unit_mislabel", "decimal_shift",
    "implausible_value", "internal_inconsistency", "category_mismatch",
    "price_misrepresentation", "exaggerated_claim", "cross_listing_conflict",
]

PERFORMANCE_ATTRS = {"battery_life", "range", "max_gain", "max_magnification",
                     "load_capacity", "max_user_weight", "max_speed"}

REGIONS = {  # name: (prob, unit system, currency, decimal-comma prob)
    "US": (0.40, "imperial", "USD", 0.0),
    "EU": (0.25, "metric", "EUR", 0.5),
    "UK": (0.10, "mixed", "GBP", 0.0),
    "IN": (0.15, "metric", "INR", 0.0),
    "KE": (0.10, "metric", "KES", 0.0),
}
COUNTRY = {"US": "United States", "EU": "Germany", "UK": "United Kingdom",
           "IN": "India", "KE": "Kenya"}

_SYL = ["ve", "lo", "ra", "mi", "ta", "no", "ka", "si", "do", "fe", "lu", "an",
        "or", "is", "el", "qu", "za", "pe", "ri", "mo", "bel", "tor", "vin", "sol"]
_SUFFIX = ["Mobility", "Medical", "Care", "Access", "Health", "Labs", "Assistive", "Tech"]
_CORP = ["", " Ltd.", " Inc.", " GmbH", " Pvt Ltd", " LLC"]
_COLOR = ["", "", "", " - Blue", " - Black", " (Grey)", " Red"]


# ---------------------------------------------------------------------------
# 1. canonical entity sampling
# ---------------------------------------------------------------------------
def _clip(x, lo, hi):
    return np.clip(x, lo, hi)


def sample_entities(sub: str, n: int, rng: np.random.Generator) -> dict:
    N = rng.normal
    ch = lambda opts: rng.choice(opts, n)  # noqa: E731
    v: dict[str, np.ndarray] = {}
    if sub == "manual_wheelchair":
        v["weight"] = _clip(N(15.5, 3.0, n), 8.5, 24)
        v["seat_width"] = ch([36, 38, 41, 43, 46, 48, 51]).astype(float)
        v["max_user_weight"] = np.round((100 + (v["seat_width"] - 36) * 3 + N(0, 8, n)) / 5) * 5
        logp = np.log(600) + 0.12 * (18 - v["weight"]) + 0.004 * (v["max_user_weight"] - 100)
    elif sub == "power_wheelchair":
        v["weight"] = _clip(N(110, 25, n), 55, 180)
        v["battery_capacity"] = ch([480, 600, 720, 900, 1200, 1440]).astype(float)
        cons = _clip(N(28, 4, n), 18, 40)
        v["range"] = v["battery_capacity"] / cons
        v["max_speed"] = ch([6, 8, 10, 12]).astype(float)
        v["max_user_weight"] = np.round((136 + (v["weight"] - 110) * 0.6 + N(0, 12, n)) / 5) * 5
        logp = np.log(5000) + 0.6 * np.log(v["battery_capacity"] / 720) + 0.05 * (v["max_speed"] - 6)
    elif sub == "rollator":
        v["weight"] = _clip(N(7.5, 1.2, n), 4.5, 11)
        v["max_user_weight"] = ch([113, 136, 159, 181]).astype(float)
        v["seat_height"] = _clip(N(55, 3, n), 45, 65)
        logp = np.log(150) + 0.006 * (v["max_user_weight"] - 113) + 0.05 * (v["weight"] - 7.5)
    elif sub == "axillary_crutches":
        v["weight"] = _clip(N(1.1, 0.2, n), 0.6, 1.8)
        v["min_user_height"] = _clip(N(122, 6, n), 105, 140)
        v["max_user_height"] = v["min_user_height"] + _clip(N(58, 6, n), 40, 75)
        v["max_user_weight"] = ch([113, 136, 159]).astype(float)
        logp = np.log(40) + 0.004 * (v["max_user_weight"] - 113) - 0.3 * (v["weight"] - 1.1)
    elif sub == "electronic_magnifier":
        v["min_magnification"] = ch([1.5, 2, 3, 4]).astype(float)
        v["max_magnification"] = np.round(v["min_magnification"] * rng.uniform(4, 10, n))
        scr_in = ch([3.5, 4.3, 5.0, 7.0])
        v["screen_size"] = scr_in * 2.54
        v["battery_life"] = _clip(N(3.5, 0.8, n), 1.5, 6)
        v["weight"] = (100 + 35 * scr_in + N(0, 20, n)) / 1000
        logp = np.log(400) + 0.25 * (scr_in - 5) + 0.2 * np.log(v["max_magnification"] / 10)
    elif sub == "braille_display":
        v["cells"] = ch([14, 20, 32, 40, 80]).astype(float)
        v["weight"] = _clip(0.15 + 0.022 * v["cells"] + N(0, 0.08, n), 0.25, 3)
        v["battery_life"] = _clip(N(18, 5, n), 6, 40)
        logp = np.log(800 + 105 * v["cells"])
    elif sub == "white_cane":
        v["length"] = ch(np.arange(107, 158, 5)).astype(float)
        v["weight"] = _clip(N(0.23, 0.05, n), 0.12, 0.4)
        v["segments"] = ch([1, 4, 5, 6]).astype(float)
        logp = np.log(35) + 0.08 * (v["segments"] > 1) - 1.5 * (v["weight"] - 0.23)
    elif sub == "hearing_aid":
        v["max_gain"] = _clip(N(58, 8, n), 35, 80)
        v["max_output"] = v["max_gain"] + _clip(N(60, 5, n), 45, 75)
        disposable = rng.random(n) < 0.4  # zinc-air 312/13 cells last several days
        v["battery_life"] = np.where(disposable, _clip(N(120, 25, n), 70, 200), _clip(N(22, 4, n), 12, 36))
        logp = np.log(1200) + 0.02 * (v["max_gain"] - 58)
    elif sub == "speech_generating_device":
        scr_in = ch([8.0, 10.1, 12.0, 13.3, 15.0])
        v["screen_size"] = scr_in * 2.54
        v["weight"] = _clip(0.35 + 0.13 * scr_in + N(0, 0.15, n), 0.8, 3.5)
        v["battery_life"] = _clip(N(10, 3, n), 4, 24)
        logp = np.log(6000) + 0.08 * (scr_in - 10)
    elif sub == "shower_chair":
        v["max_user_weight"] = ch([113, 136, 159, 181, 227]).astype(float)
        v["weight"] = _clip(N(3.5, 1.0, n) + 0.01 * (v["max_user_weight"] - 136), 1.8, 8)
        v["min_seat_height"] = _clip(N(43, 3, n), 35, 52)
        v["max_seat_height"] = v["min_seat_height"] + _clip(N(13, 3, n), 6, 22)
        logp = np.log(70) + 0.006 * (v["max_user_weight"] - 113)
    elif sub == "portable_ramp":
        v["length"] = np.round(rng.uniform(60, 365, n) / 15) * 15
        v["weight"] = _clip(3.2 * v["length"] / 100 + N(0, 1.2, n), 1.5, 20)
        v["load_capacity"] = ch([270, 300, 360]).astype(float)
        v["max_rise"] = v["length"] * rng.uniform(1 / 12, 1 / 6, n)
        logp = np.log(90) + 0.55 * np.log(v["length"] / 60) + 0.002 * (v["load_capacity"] - 270)
    elif sub == "medication_dispenser":
        v["compartments"] = ch([7, 14, 21, 28]).astype(float)
        v["alarms_per_day"] = ch([1, 2, 3, 4, 6]).astype(float)
        v["battery_life"] = _clip(N(60, 25, n), 10, 180) * 24
        v["weight"] = _clip(N(0.9, 0.3, n), 0.3, 2)
        logp = np.log(80) + 0.015 * v["compartments"] + 0.05 * v["alarms_per_day"]
    else:
        raise ValueError(sub)
    sd = {"hearing_aid": 0.45, "rollator": 0.40, "braille_display": 0.15}.get(sub, 0.35)
    v["price_usd"] = np.exp(logp + N(0, sd, n))
    return v


# ---------------------------------------------------------------------------
# 2. surface rendering helpers
# ---------------------------------------------------------------------------
UNIT_CHOICES = {  # dimension -> {system: [(surface unit, factor from canonical)]}
    "mass": {"imperial": [("lbs", 1 / 0.45359237), ("lb", 1 / 0.45359237)],
             "metric": [("kg", 1.0)], "metric_small": [("g", 1000.0)],
             "imperial_small": [("oz", 1 / 0.028349523)]},
    "length": {"imperial": [("in", 1 / 2.54), ('"', 1 / 2.54), ("inches", 1 / 2.54)],
               "metric": [("cm", 1.0), ("mm", 10.0)]},
    "distance": {"imperial": [("mi", 1 / 1.609344), ("miles", 1 / 1.609344)],
                 "metric": [("km", 1.0)]},
    "speed": {"imperial": [("mph", 1 / 1.609344)], "metric": [("km/h", 1.0), ("kph", 1.0)]},
    "energy": {"imperial": [("Wh", 1.0)], "metric": [("Wh", 1.0)]},
    "time": {"imperial": [("h", 1.0), ("hrs", 1.0), ("hours", 1.0)],
             "metric": [("h", 1.0), ("hours", 1.0)]},
    "level": {"imperial": [("dB", 1.0), ("dB SPL", 1.0)], "metric": [("dB", 1.0)]},
    "ratio": {"imperial": [("x", 1.0), ("×", 1.0)], "metric": [("x", 1.0)]},
    "count": {"imperial": [("", 1.0)], "metric": [("", 1.0)]},
}


def _fmt_number(x: float, decimals: int, dec_comma: bool, thousands: bool) -> str:
    s = f"{x:,.{decimals}f}" if thousands else f"{x:.{decimals}f}"
    if decimals > 0:
        s = s.rstrip("0").rstrip(".") if "." in s else s
    if dec_comma:
        s = s.replace(",", " ").replace(".", ",")  # thousands -> space, decimal -> comma
    return s


def _typo(s: str, rng) -> str:
    if len(s) < 5:
        return s
    i = int(rng.integers(1, len(s) - 2))
    if rng.random() < 0.5:
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]  # transpose
    return s[:i] + s[i + 1:]  # drop


def render_key(attr: str, rng, het: float) -> tuple[str, bool]:
    """Returns (surface key, is_unseen_alias)."""
    seed, extra = SEED_ALIASES[attr], EXTRA_ALIASES[attr]
    unseen = rng.random() < min(0.95, 0.35 * het)
    key = extra[rng.integers(len(extra))] if unseen else seed[rng.integers(len(seed))]
    r = rng.random()
    if r < 0.45:
        key = key.title()
    elif r < 0.55:
        key = key.upper()
    elif r < 0.65:
        key = key.capitalize()
    if rng.random() < 0.04 * het:
        key = _typo(key, rng)
    if rng.random() < 0.1:
        key = key + ":"
    return key, unseen


def render_value(attr: str, canon: float, system: str, dec_comma: bool, rng, het: float,
                 sub: str, unit_override=None) -> tuple[str, str, float]:
    """Render a canonical value. Returns (value string, unit string, surface number)."""
    dim = ATTRS[attr][0]
    if unit_override is not None:
        unit, factor = unit_override
    else:
        sys = system
        if system == "mixed":
            sys = "imperial" if rng.random() < 0.5 else "metric"
        if rng.random() < 0.15 * het and dim in ("mass", "length", "distance", "speed"):
            sys = "imperial" if sys == "metric" else "metric"  # listings mix systems
        if dim == "mass" and canon < 1.5 and rng.random() < 0.7:
            sys = sys + "_small" if (sys + "_small") in UNIT_CHOICES["mass"] else sys
        if attr == "screen_size":
            sys = "imperial"  # screens are quoted in inches almost everywhere
        if attr == "battery_life" and sub == "medication_dispenser":
            opts = [("days", 1 / 24.0)]
        elif attr == "length" and sub == "portable_ramp" and sys == "imperial":
            opts = [("ft", 1 / 30.48), ("in", 1 / 2.54)]
        elif attr == "length" and sub == "portable_ramp":
            opts = [("m", 0.01), ("cm", 1.0)]
        else:
            opts = UNIT_CHOICES[dim][sys]
        unit, factor = opts[rng.integers(len(opts))]
    x = canon * factor
    decimals = 0 if (dim == "count" or abs(x) >= 100) else (1 if abs(x) >= 10 else 2)
    thousands = abs(x) >= 1000 and rng.random() < 0.6
    s = _fmt_number(x, decimals, dec_comma, thousands)
    if dim == "ratio" and rng.random() < 0.5:
        return f"{s}{unit}", "", x
    if unit and rng.random() < 0.6:
        return f"{s} {unit}", "", x
    return s, unit, x


def render_price(usd: float, currency: str, dec_comma: bool, rng) -> str:
    x = usd * FX_PER_USD[currency]
    r = rng.random()
    if currency == "INR" and r < 0.4:  # Indian digit grouping
        s = f"{int(round(x))}"
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        return "₹" + ",".join(groups + [tail]) if groups else "₹" + tail
    if r < 0.25:
        sym = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹", "KES": "KSh "}[currency]
        return sym + _fmt_number(x, 2, dec_comma, thousands=True)
    return _fmt_number(x, 2, dec_comma, thousands=False)


def _brand(rng) -> str:
    k = rng.integers(2, 4)
    return "".join(rng.choice(_SYL, k)).capitalize()


# Non-schema specification rows ("distractors"): real listings carry many
# quantities outside the verification schema (depths, wheel sizes, storage, volts).
# (key, dimension, low, high, fixed unit or None). Canonical units as in ATTRS.
DISTRACTORS = {
    "manual_wheelchair": [("Seat Depth", "length", 38, 48, None), ("Overall Width", "length", 58, 72, None),
                          ("Folded Width", "length", 28, 36, None), ("Back Height", "length", 38, 48, None),
                          ("Rear Wheel Size", "length", 50, 61, None), ("Shipping Weight", "mass", 16, 25, None),
                          ("Carry Weight", "mass", 7, 14, None), ("Overall Height", "length", 85, 100, None)],
    "power_wheelchair": [("Battery Weight", "mass", 10, 15, None), ("Base Weight", "mass", 40, 65, None),
                         ("Turning Radius", "length", 50, 65, None), ("Ground Clearance", "length", 2.5, 8, None),
                         ("Battery Voltage", "count", 12, 24, "Volts"), ("Battery Charger", "count", 3, 8, "amp"),
                         ("Battery Size", "count", 30, 75, "Ah"), ("Seat Depth", "length", 40, 51, None)],
    "rollator": [("Handle Height", "length", 75, 95, None), ("Wheel Size", "length", 15, 25, None),
                 ("Folded Width", "length", 25, 35, None), ("Seat Width", "length", 40, 48, None),
                 ("Overall Length", "length", 65, 80, None)],
    "axillary_crutches": [("Adjustment Increment", "length", 2.54, 2.54, None), ("Overall Height", "length", 110, 150, None),
                          ("Tip Diameter", "length", 3, 5, None)],
    "electronic_magnifier": [("Charge Time", "time", 3, 5, None), ("Brightness", "count", 300, 600, "cd/m2"),
                             ("Battery", "count", 2000, 3500, "mAh"), ("Field of view", "length", 5, 9, None)],
    "braille_display": [("Internal storage", "count", 8, 32, "GB"), ("RAM", "count", 128, 512, "MB"),
                        ("Battery capacity", "count", 2000, 3000, "mAh"), ("Charging time", "time", 3, 5, None),
                        ("Speaker output", "count", 1, 2, "W")],
    "white_cane": [("Diameter", "length", 0.9, 1.3, None), ("Grip Length", "length", 20, 26, None)],
    "hearing_aid": [("Gain (HFA)", "level", 35, 55, None), ("OSPL90 (HFA)", "level", 100, 118, None),
                    ("Battery current", "count", 1, 2, "mA"), ("Charging time", "time", 2, 4, None),
                    ("Listening programs", "count", 3, 6, None)],
    "speech_generating_device": [("RAM", "count", 4, 16, "GB"), ("Storage", "count", 64, 256, "GB"),
                                 ("Charge Time", "time", 3, 5, None), ("Speakers", "count", 2, 10, "W")],
    "shower_chair": [("Seat Depth", "length", 30, 42, None), ("Seat Width", "length", 40, 55, None),
                     ("Base Width", "length", 40, 50, None)],
    "portable_ramp": [("Usable Width", "length", 70, 80, None), ("Folded Height", "length", 8, 12, None)],
    "medication_dispenser": [("Alarm Duration", "time", 0.5, 1.5, None), ("Volume Levels", "count", 3, 3, None),
                             ("Tray Refill (days)", "count", 7, 28, None)],
}
PERF_UPTO = {"range", "max_speed", "battery_life", "max_user_weight", "load_capacity", "max_magnification"}


def _decorate(vs: str, us: str, attr: str, system: str, canon: float, rng, het: float) -> str:
    """Real-world value phrasings: 'Up to', 'approx.', dual units, trailing notes."""
    if us:  # unit in a separate field: leave the value bare
        return vs
    r = rng.random()
    if attr in PERF_UPTO and r < 0.15 * het:
        vs = "Up to " + vs
    elif r < 0.22 * het:
        vs = "Approx. " + vs
    if rng.random() < 0.15 * het and ATTRS[attr][0] in ("mass", "length", "distance", "speed"):
        dim = ATTRS[attr][0]
        imperial_units = {u for u, _ in UNIT_CHOICES[dim]["imperial"]} | {"oz", "ft"}
        shown = vs.split()[-1] if " " in vs else vs.lstrip("0123456789.,")
        other = "metric" if shown in imperial_units else "imperial"
        u2, f2 = UNIT_CHOICES[dim][other][0]
        vs = f"{vs} ({canon * f2:.1f} {u2})"
    if rng.random() < 0.05 * het:
        vs = vs + rng.choice([" (standard)", " (typical use)", " *"])
    return vs


# ---------------------------------------------------------------------------
# 3. corpus generation
# ---------------------------------------------------------------------------
def generate(n_listings: int = 10000, prevalence: float = 0.2, het: float = 1.0,
             seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (listings, specs). Ground truth is in listings['defects'] and
    specs['true_attr'] / specs['true_value']."""
    rng = np.random.default_rng(seed)
    subs = list(SUBCATEGORIES)
    w = np.array([SUBCATEGORIES[s][3] for s in subs])
    w = w / w.sum()

    # entities: listings-per-entity ~ {1:.55, 2:.25, 3:.12, 4:.08} -> mean 1.73
    n_ent = int(n_listings / 1.6) + 10
    ent_sub = rng.choice(len(subs), n_ent, p=w)
    ent_k = rng.choice([1, 2, 3, 4], n_ent, p=[0.55, 0.25, 0.12, 0.08])

    ent_anchor = rng.random(n_ent) < 0.7  # manufacturer lists its own product
    n_mfr = max(20, n_ent // 25)
    mfr_names = [f"{_brand(rng)} {rng.choice(_SUFFIX)}" for _ in range(n_mfr)]
    ent_mfr = rng.integers(0, n_mfr, n_ent)
    ent_model = [f"{''.join(rng.choice(list('ABCDEFGHKLMNPRSTVXZ'), 2))}-{rng.integers(100, 999)}"
                 for _ in range(n_ent)]

    canon: dict[int, dict] = {}
    for si, sub in enumerate(subs):
        idx = np.where(ent_sub == si)[0]
        if len(idx) == 0:
            continue
        vals = sample_entities(sub, len(idx), rng)
        for j, e in enumerate(idx):
            canon[e] = {a: float(vals[a][j]) for a in vals}

    region_names = list(REGIONS)
    region_p = np.array([REGIONS[r][0] for r in region_names])

    listings, specs = [], []
    lid = 0
    for e in range(n_ent):
        sub = subs[ent_sub[e]]
        cat, sublabel, attrs, _ = SUBCATEGORIES[sub]
        mfr = mfr_names[ent_mfr[e]]
        for k in range(ent_k[e]):
            if lid >= n_listings:
                break
            region = region_names[rng.choice(len(region_names), p=region_p)]
            _, system, currency, dcp = REGIONS[region]
            dec_comma = rng.random() < dcp
            seller = "manufacturer" if (k == 0 and ent_anchor[e]) else "distributor"
            # name / manufacturer surface variation
            model = ent_model[e] if rng.random() < 0.7 else ent_model[e].replace("-", "")
            base = f"{mfr.split()[0]} {model}"
            r = rng.random()
            name = (base if r < 0.4 else base.upper() if r < 0.55 else
                    f"{base} {sublabel.rstrip('s')}" if r < 0.8 else f"{model} by {mfr.split()[0]}")
            name += _COLOR[rng.integers(len(_COLOR))] if seller == "distributor" else ""
            mname = mfr + _CORP[rng.integers(len(_CORP))]
            if rng.random() < 0.15:
                mname = mname.lower()

            vals = dict(canon[e])
            # resellers round / restate values slightly (legitimate small differences)
            if seller == "distributor":
                for a in attrs:
                    if ATTRS[a][0] != "count":
                        vals[a] *= 1 + rng.normal(0, 0.01)
                vals["price_usd"] *= np.exp(rng.normal(0.05, 0.08))

            rec = dict(listing_id=lid, entity_id=e, subcategory=sub, category=cat,
                       subcategory_label=sublabel, name=name, manufacturer=mname,
                       seller_type=seller, region=region, country=COUNTRY[region],
                       currency=currency, dec_comma=dec_comma,
                       intended_use=f"Assistive {sublabel.lower()} for daily use.",
                       intended_users="Adults and older adults with functional limitations.",
                       website_url=f"https://example.org/{lid}" if rng.random() < 0.85 else "",
                       has_evidence_doc=bool(rng.random() < 0.8),
                       defects=[])
            unit_override: dict[str, tuple] = {}
            declared_sub = sub

            # ---------------- defect injection ----------------
            if rng.random() < prevalence:
                n_def = 2 if rng.random() < 0.15 else 1
                applicable = list(DEFECT_TYPES)
                if sub not in CONSTRAINTS:
                    applicable.remove("internal_inconsistency")
                if not any(ATTRS[a][0] in ("mass", "length") for a in attrs):
                    applicable.remove("unit_mislabel")
                if seller != "distributor":
                    applicable.remove("cross_listing_conflict")
                if not (set(attrs) & PERFORMANCE_ATTRS):
                    applicable.remove("exaggerated_claim")
                chosen = list(rng.choice(applicable, size=n_def, replace=False))
                for d in chosen:
                    b = BOUNDS[sub]
                    if d == "missing_required":
                        f = rng.choice(["manufacturer", "intended_use", "intended_users", "country"])
                        rec[f] = ""
                    elif d == "price_inversion":
                        pass  # applied at price rendering time
                    elif d == "unit_mislabel":
                        cand = [a for a in attrs if ATTRS[a][0] in ("mass", "length")]
                        a = cand[rng.integers(len(cand))]
                        # value expressed in imperial but labelled metric
                        unit_override[a] = (("kg", 1 / 0.45359237) if ATTRS[a][0] == "mass"
                                            else ("cm", 1 / 2.54))
                    elif d == "decimal_shift":
                        cand = [a for a in attrs if ATTRS[a][0] != "count"]
                        a = cand[rng.integers(len(cand))]
                        vals[a] *= 10.0 if rng.random() < 0.5 else 0.1
                    elif d == "implausible_value":
                        a = attrs[rng.integers(len(attrs))]
                        lo, hi = b[a]
                        vals[a] = hi * rng.uniform(1.5, 5) if rng.random() < 0.6 else lo / rng.uniform(1.5, 5)
                    elif d == "internal_inconsistency":
                        _violate(sub, vals, rng)
                    elif d == "category_mismatch":
                        others = [s for s in subs if SUBCATEGORIES[s][0] != cat]
                        declared_sub = others[rng.integers(len(others))]
                    elif d == "price_misrepresentation":
                        vals["price_usd"] *= rng.uniform(3, 8) if rng.random() < 0.6 else rng.uniform(0.12, 0.33)
                    elif d == "exaggerated_claim":
                        cand = [a for a in attrs if a in PERFORMANCE_ATTRS]
                        a = cand[rng.integers(len(cand))]
                        vals[a] = min(vals[a] * rng.uniform(1.6, 2.5), b[a][1] * 0.98)
                    elif d == "cross_listing_conflict":
                        cand = [a for a in attrs if ATTRS[a][0] != "count"]
                        a = cand[rng.integers(len(cand))]
                        f = rng.uniform(1.3, 2.0)
                        vals[a] = vals[a] * f if rng.random() < 0.5 else vals[a] / f
                    rec["defects"].append(d)

            if declared_sub != sub:
                rec["category"] = SUBCATEGORIES[declared_sub][0]
                rec["subcategory_label"] = SUBCATEGORIES[declared_sub][1]
            rec["declared_subcategory"] = declared_sub

            # price
            p = vals["price_usd"]
            pmin, pmax = p, p * (1 if rng.random() < 0.6 else rng.uniform(1.05, 1.3))
            if "price_inversion" in rec["defects"]:
                pmin, pmax = pmax * rng.uniform(1.1, 1.6), pmin
            rec["price_min"] = render_price(pmin, currency, dec_comma, rng)
            rec["price_max"] = render_price(pmax, currency, dec_comma, rng)
            rec["true_price_usd"] = float(pmin)

            for a in attrs:
                key, unseen = render_key(a, rng, het)
                vs, us, _ = render_value(a, vals[a], system, dec_comma, rng, het, sub,
                                         unit_override.get(a))
                if a not in unit_override:
                    vs = _decorate(vs, us, a, system if system != "mixed" else "metric", vals[a], rng, het)
                true_val = vals[a] * (1 / 0.45359237 if a in unit_override and ATTRS[a][0] == "mass"
                                      else 1 / 2.54 if a in unit_override else 1.0)
                specs.append((lid, key, vs, us, a, true_val, unseen))
            # non-schema distractor rows
            pool = DISTRACTORS[sub]
            for j in rng.choice(len(pool), size=min(len(pool), int(rng.integers(1, 6))), replace=False):
                dkey, ddim, lo, hi, fixed = pool[j]
                x = rng.uniform(lo, hi)
                if fixed:
                    dvs = f"{x:.0f} {fixed}"
                else:
                    sysd = "imperial" if system == "imperial" else "metric"
                    du, df = UNIT_CHOICES[ddim][sysd][0]
                    dvs = f"{x * df:.1f} {du}".replace(".0 ", " ")
                specs.append((lid, dkey, dvs, "", "other", float("nan"), False))
            listings.append(rec)
            lid += 1
        if lid >= n_listings:
            break

    L = pd.DataFrame(listings)
    L["is_defective"] = L["defects"].map(len) > 0
    S = pd.DataFrame(specs, columns=["listing_id", "raw_key", "raw_value", "raw_unit",
                                     "true_attr", "true_value", "unseen_alias"])
    return L, S


def _violate(sub: str, v: dict, rng) -> None:
    """Minimally break the subcategory's cross-field constraint."""
    if sub == "manual_wheelchair":
        v["max_user_weight"] = v["weight"] * rng.uniform(1.5, 2.8)
    elif sub == "power_wheelchair":
        v["range"] = v["battery_capacity"] / rng.uniform(6, 11)
    elif sub == "axillary_crutches":
        v["min_user_height"], v["max_user_height"] = v["max_user_height"], v["min_user_height"]
    elif sub == "electronic_magnifier":
        v["min_magnification"], v["max_magnification"] = v["max_magnification"], v["min_magnification"]
    elif sub == "hearing_aid":
        v["max_gain"] = rng.uniform(82, 92)  # gain quoted above the output ceiling
        v["max_output"] = v["max_gain"] - rng.uniform(1, 10)
    elif sub == "shower_chair":
        v["min_seat_height"], v["max_seat_height"] = v["max_seat_height"], v["min_seat_height"]
    elif sub == "portable_ramp":
        v["max_rise"] = v["length"] * rng.uniform(0.4, 0.7)
    elif sub == "medication_dispenser":
        v["alarms_per_day"] = v["compartments"] + rng.integers(1, 5)
