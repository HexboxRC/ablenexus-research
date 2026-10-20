"""Gold canonical values for schema rows of the real corpus.

Written independently of the pipeline parser: every (number, unit) mention in the value
text is extracted with its own grammar (feet-inches, stones-pounds, fractions, unit words),
converted to the canonical unit, and the set of acceptable values is stored (a list of seat
widths or cane lengths yields several acceptable values). Every output row was reviewed by
hand; corrections are in MANUAL.
"""
import re
import math
import pandas as pd

CANON = {  # attr -> dimension
    "weight": "mass", "max_user_weight": "mass", "load_capacity": "mass",
    "seat_width": "length", "seat_height": "length", "min_user_height": "length", "max_user_height": "length",
    "min_seat_height": "length", "max_seat_height": "length", "screen_size": "length", "length": "length",
    "max_rise": "length", "battery_capacity": "energy", "range": "distance", "max_speed": "speed",
    "battery_life": "time", "min_magnification": "ratio", "max_magnification": "ratio",
    "cells": "count", "segments": "count", "compartments": "count", "alarms_per_day": "count",
    "max_gain": "level", "max_output": "level",
}
U = {  # unit word -> (dimension, factor)
    "kg": ("mass", 1), "kgs": ("mass", 1), "kg's": ("mass", 1), "g": ("mass", .001), "grams": ("mass", .001),
    "lb": ("mass", .45359237), "lbs": ("mass", .45359237), "pounds": ("mass", .45359237), "ib": ("mass", .45359237),
    "oz": ("mass", .028349523), "stone": ("mass", 6.35029318), "st": ("mass", 6.35029318),
    "cm": ("length", 1), "cms": ("length", 1), "mm": ("length", .1), "m": ("length", 100),
    "in": ("length", 2.54), "inch": ("length", 2.54), "inches": ("length", 2.54), '"': ("length", 2.54),
    "″": ("length", 2.54), "˝": ("length", 2.54), "''": ("length", 2.54),
    "ft": ("length", 30.48), "feet": ("length", 30.48), "'": ("length", 30.48), "-ft": ("length", 30.48),
    "h": ("time", 1), "hr": ("time", 1), "hrs": ("time", 1), "hour": ("time", 1), "hours": ("time", 1),
    "days": ("time", 24), "day": ("time", 24),
    "mph": ("speed", 1.609344), "km/h": ("speed", 1), "kmh": ("speed", 1),
    "miles": ("distance", 1.609344), "mile": ("distance", 1.609344), "mi": ("distance", 1.609344),
    "km": ("distance", 1), "kilometres": ("distance", 1),
    "db": ("level", 1), "dbspl": ("level", 1), "db spl": ("level", 1),
    "x": ("ratio", 1), "wh": ("energy", 1),
}
TOK = re.compile(r"(\d+(?:[.,]\d+)?)(?:\s*-\s*1/2|\s*¾|\s*¼|\s*1/4|\s*3/4)?\s*(db\s?spl|dbspl|km/h|kg's|kgs|kg|kilometres|grams|g\b|lbs|lb|ib|pounds|oz|stone|st\b|cms|cm|mm|m\b|inches|inch|in\b|''|\"|″|˝|'|-ft|ft|feet|hours|hour|hrs|hr|h\b|days|day|mph|kmh|miles|mile|mi\b|km|db|x|wh)?", re.I)


def mentions(text):
    t = text.replace("½", ".5")
    out = []
    # feet-inch notation 5'10" -> inches
    for m in re.finditer(r"(\d)\s*'\s*(\d{1,2})\s*\"", t):
        out.append(((int(m.group(1)) * 12 + int(m.group(2))) * 2.54, "length", m.start()))
    t2 = re.sub(r"(\d)\s*'\s*(\d{1,2})\s*\"", " ", t)
    # stones + pounds
    for m in re.finditer(r"(\d+)\s*st(?:one)?\s+(\d+)\s*lbs?", t2, re.I):
        out.append((int(m.group(1)) * 6.35029318 + int(m.group(2)) * .45359237, "mass", m.start()))
    t2 = re.sub(r"(\d+)\s*st(?:one)?\s+(\d+)\s*lbs?", " ", t2, flags=re.I)
    last_unit = None
    raw = []
    for m in TOK.finditer(t2):
        num = float(m.group(1).replace(",", "."))
        u = (m.group(2) or "").lower().strip()
        raw.append([num, u, m.start()])
    # a bare number followed later by a unit in a range/list inherits that unit ("16-21 inch", "45 - 53\"")
    for i in range(len(raw) - 1, -1, -1):
        if raw[i][1]:
            last_unit = raw[i][1]
        elif last_unit:
            raw[i][1] = last_unit
    for num, u, pos in raw:
        if u in U:
            d, f = U[u]
            out.append((num * f, d, pos))
        else:
            out.append((num, "count", pos))
    return sorted(out, key=lambda x: x[2])


def gold(attr_label, text):
    attrs = attr_label.split("|")
    dim = CANON[attrs[0]]
    ms = [v for v, d, _ in mentions(text) if d == dim or (dim in ("ratio", "count", "level") and d == "count")]
    if dim == "length" and not ms:  # unitless metric rows on UK pages are cm by convention of that page
        ms = [v for v, d, _ in mentions(text) if d == "count"]
    if not ms:
        return {a: [] for a in attrs}
    if len(attrs) == 2:
        return {attrs[0]: [ms[0]], attrs[1]: [ms[1]] if len(ms) > 1 else []}
    return {attrs[0]: ms}


# Manual corrections after review: (listing_id, raw_key) -> {attr: [values]}
MANUAL = {
    (12, "Component Weights"): {"weight": [91.63, 91.5]},          # battery weight excluded
    (18, "Operating Range"): {"range": [38.62, 54.72]},            # 'U1'/'50 AH' are battery names
    (44, "Screen"): {"screen_size": [12.7]},
    (46, "7 levels of magnification"): {"min_magnification": [4.5], "max_magnification": [20.0]},
    (47, "Battery life"): {"battery_life": [20.0]},
    (53, "Power Source"): {"battery_life": [3.5]},                 # recharge time excluded
    (54, "power source"): {"battery_life": [3.5]},
    (65, "Number of Sections"): {"segments": [4.0, 5.0]},
    (69, "Usable Size"): {"length": [60.96]}, (70, "Usable Size"): {"length": [91.44]},
    (71, "Usable Size"): {"length": [121.92]}, (72, "Usable Size"): {"length": [182.88]},
    (75, "Usable size"): {"length": [60.96]}, (76, "Usable size"): {"length": [91.44]},
    (77, "Usable size"): {"length": [152.4]}, (78, "Usable size"): {"length": [243.84]},
    (69, "Weight"): {"weight": [5.44]}, (70, "Weight"): {"weight": [7.26]},      # '6 lbs. each (2 sections)'
    (71, "Weight"): {"weight": [9.07]}, (72, "Weight"): {"weight": [13.61]},
    (83, "Height Accommodation"): {"max_rise": [40.64]}, (84, "Height Accommodation"): {"max_rise": [40.64]},
    (85, "Height Accommodation"): {"max_rise": [40.64]},
    (92, "Compartments"): {"compartments": [28.0]}, (100, "Capacity"): {"compartments": [28.0]},
    (102, "Dosage Options"): {"alarms_per_day": [6.0]},
    (127, "Watt Hours"): {"battery_capacity": [840.0]},
    (129, "Length"): {"length": [137.16, 150.0, 152.4]},           # '105cm (54 inches)' is itself an error
}
