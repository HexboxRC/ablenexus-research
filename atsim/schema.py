"""Domain schema shared by the generator and the verification pipeline.

Two kinds of knowledge live here and are kept deliberately separate:

* PIPELINE knowledge (what a real verifier is allowed to know): canonical
  attributes, their physical dimension, a small SEED alias list per attribute,
  the unit lexicon, wide physical-plausibility bounds, and declarative
  cross-field constraints per subcategory.
* GENERATOR-ONLY knowledge: EXTRA aliases the pipeline never sees, used to
  simulate the long tail of how real listings name the same specification.
"""

# ---------------------------------------------------------------------------
# Canonical attributes: name -> (dimension, canonical unit)
# ---------------------------------------------------------------------------
ATTRS = {
    "weight": ("mass", "kg"),
    "max_user_weight": ("mass", "kg"),
    "load_capacity": ("mass", "kg"),
    "seat_width": ("length", "cm"),
    "seat_height": ("length", "cm"),
    "min_user_height": ("length", "cm"),
    "max_user_height": ("length", "cm"),
    "min_seat_height": ("length", "cm"),
    "max_seat_height": ("length", "cm"),
    "screen_size": ("length", "cm"),
    "length": ("length", "cm"),
    "max_rise": ("length", "cm"),
    "battery_capacity": ("energy", "Wh"),
    "range": ("distance", "km"),
    "max_speed": ("speed", "km/h"),
    "battery_life": ("time", "h"),
    "min_magnification": ("ratio", "x"),
    "max_magnification": ("ratio", "x"),
    "cells": ("count", ""),
    "segments": ("count", ""),
    "compartments": ("count", ""),
    "alarms_per_day": ("count", ""),
    "max_gain": ("level", "dB"),
    "max_output": ("level", "dB"),
}

# Seed aliases: the only key vocabulary the pipeline is given.
SEED_ALIASES = {
    "weight": ["weight", "net weight", "product weight"],
    "max_user_weight": ["max user weight", "weight capacity", "maximum user weight"],
    "load_capacity": ["load capacity", "max load", "weight capacity"],
    "seat_width": ["seat width"],
    "seat_height": ["seat height"],
    "min_user_height": ["min user height", "minimum user height"],
    "max_user_height": ["max user height", "maximum user height"],
    "min_seat_height": ["min seat height", "minimum seat height"],
    "max_seat_height": ["max seat height", "maximum seat height"],
    "screen_size": ["screen size", "display size"],
    "length": ["length"],
    "max_rise": ["max rise", "rise"],
    "battery_capacity": ["battery capacity", "battery"],
    "range": ["range", "driving range"],
    "max_speed": ["max speed", "top speed"],
    "battery_life": ["battery life"],
    "min_magnification": ["min magnification"],
    "max_magnification": ["max magnification"],
    "cells": ["braille cells", "cells"],
    "segments": ["segments", "sections"],
    "compartments": ["compartments"],
    "alarms_per_day": ["alarms per day"],
    "max_gain": ["max gain", "peak gain"],
    "max_output": ["max output", "ospl90"],
}

# Generator-only aliases (unseen by the pipeline).
EXTRA_ALIASES = {
    "weight": ["chair weight", "weight (without footrests)", "transport weight",
               "device weight", "unit weight", "wt."],
    "max_user_weight": ["user weight limit", "max. user weight", "weight limit",
                        "maximum load (user)", "max user wt", "user capacity"],
    "load_capacity": ["maximum load", "load rating", "rated load", "capacity"],
    "seat_width": ["width of seat", "seat width (between armrests)", "seat w."],
    "seat_height": ["height of seat", "seat-to-floor height", "seat ht."],
    "min_user_height": ["user height (min)", "fits users from", "user height from"],
    "max_user_height": ["user height (max)", "fits users up to", "user height to"],
    "min_seat_height": ["seat height (lowest)", "lowest seat height", "seat height min."],
    "max_seat_height": ["seat height (highest)", "highest seat height", "seat height max."],
    "screen_size": ["screen", "display (diagonal)", "screen diagonal"],
    "length": ["overall length", "total length", "cane length", "ramp length"],
    "max_rise": ["maximum rise", "rise height", "max. rise"],
    "battery_capacity": ["battery energy", "pack capacity", "batt. capacity"],
    "range": ["range per charge", "max range", "travel distance", "distance per charge"],
    "max_speed": ["maximum speed", "speed (max)", "forward speed"],
    "battery_life": ["runtime", "battery runtime", "operating time",
                     "battery life (typical)", "hours per charge"],
    "min_magnification": ["magnification (min)", "lowest magnification", "zoom min."],
    "max_magnification": ["magnification (max)", "highest magnification", "zoom max."],
    "cells": ["number of cells", "cell count", "display cells"],
    "segments": ["number of segments", "folding sections"],
    "compartments": ["number of compartments", "dose compartments", "slots"],
    "alarms_per_day": ["daily alarms", "reminders per day", "alarms/day"],
    "max_gain": ["full-on gain", "gain (max)", "maximum gain"],
    "max_output": ["maximum output", "output (max)", "peak ospl90", "max output spl"],
}

# ---------------------------------------------------------------------------
# Unit lexicon: surface token -> (dimension, factor to canonical unit)
# ---------------------------------------------------------------------------
UNITS = {
    # mass -> kg
    "kg": ("mass", 1.0), "kgs": ("mass", 1.0), "kilograms": ("mass", 1.0),
    "g": ("mass", 1e-3), "grams": ("mass", 1e-3),
    "lb": ("mass", 0.45359237), "lbs": ("mass", 0.45359237), "pounds": ("mass", 0.45359237),
    "oz": ("mass", 0.028349523), "kg's": ("mass", 1.0), "stone": ("mass", 6.35029318),
    # length -> cm
    "cm": ("length", 1.0), "mm": ("length", 0.1), "m": ("length", 100.0),
    "in": ("length", 2.54), "inch": ("length", 2.54), "inches": ("length", 2.54),
    '"': ("length", 2.54), "ft": ("length", 30.48), "feet": ("length", 30.48), "foot": ("length", 30.48),
    "″": ("length", 2.54), "˝": ("length", 2.54), "''": ("length", 2.54), "cms": ("length", 1.0),
    # time -> h
    "h": ("time", 1.0), "hr": ("time", 1.0), "hrs": ("time", 1.0), "hours": ("time", 1.0), "hour": ("time", 1.0),
    "min": ("time", 1 / 60), "mins": ("time", 1 / 60),
    "days": ("time", 24.0), "day": ("time", 24.0), "d": ("time", 24.0),
    # energy -> Wh
    "wh": ("energy", 1.0), "kwh": ("energy", 1000.0),
    # speed -> km/h
    "km/h": ("speed", 1.0), "kph": ("speed", 1.0), "kmh": ("speed", 1.0),
    "mph": ("speed", 1.609344),
    # distance -> km
    "km": ("distance", 1.0), "mi": ("distance", 1.609344), "miles": ("distance", 1.609344),
    "mile": ("distance", 1.609344), "kilometres": ("distance", 1.0),
    # level -> dB
    "db": ("level", 1.0), "db spl": ("level", 1.0), "dbspl": ("level", 1.0),
    # ratio -> x
    "x": ("ratio", 1.0), "×": ("ratio", 1.0), "times": ("ratio", 1.0),
}

# Fixed conversion table used for the simulation (illustrative, not market rates).
FX_PER_USD = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "INR": 83.0, "KES": 129.0,
              # added for the real-world corpus (unused by the simulator)
              "AUD": 1.5, "CAD": 1.36, "SEK": 10.5}

# ---------------------------------------------------------------------------
# Physical plausibility bounds (canonical units). Deliberately wide: they encode
# what is physically possible for the product type, not what is typical.
# ---------------------------------------------------------------------------
BOUNDS = {
    "manual_wheelchair": {"weight": (4, 45), "max_user_weight": (40, 320), "seat_width": (25, 75)},
    "power_wheelchair": {"weight": (40, 250), "battery_capacity": (100, 3000), "range": (3, 90),
                         "max_speed": (2, 20), "max_user_weight": (60, 320)},
    "rollator": {"weight": (2, 20), "max_user_weight": (60, 320), "seat_height": (35, 80)},
    "axillary_crutches": {"weight": (0.3, 4), "min_user_height": (90, 190),
                          "max_user_height": (120, 230), "max_user_weight": (60, 320)},
    "electronic_magnifier": {"min_magnification": (1, 30), "max_magnification": (2, 100),
                             "screen_size": (5, 40), "battery_life": (0.5, 24), "weight": (0.05, 3)},
    "braille_display": {"cells": (8, 88), "weight": (0.2, 6), "battery_life": (1, 80)},
    "white_cane": {"length": (60, 200), "weight": (0.05, 1.0), "segments": (1, 10)},
    "hearing_aid": {"max_gain": (10, 95), "max_output": (80, 145), "battery_life": (4, 240)},
    "speech_generating_device": {"screen_size": (12, 45), "weight": (0.2, 8), "battery_life": (2, 40)},
    "shower_chair": {"max_user_weight": (60, 320), "weight": (1, 15),
                     "min_seat_height": (25, 70), "max_seat_height": (30, 85)},
    "portable_ramp": {"length": (30, 1000), "weight": (1, 80), "load_capacity": (100, 1000),
                      "max_rise": (2, 150)},
    "medication_dispenser": {"compartments": (4, 120), "alarms_per_day": (1, 12),
                             "battery_life": (24, 8760), "weight": (0.1, 4)},
}

# Declarative cross-field constraints: (description, callable on dict of canonical values)
# Each returns True when the constraint is SATISFIED. Missing inputs -> satisfied.
def _c(f):
    def g(v):
        try:
            return f(v)
        except (KeyError, TypeError):
            return True
    return g

CONSTRAINTS = {
    "manual_wheelchair": [("max user weight >= 3 x chair weight",
                           _c(lambda v: v["max_user_weight"] >= 3 * v["weight"]))],
    "power_wheelchair": [("range <= battery capacity / 12 Wh per km",
                          _c(lambda v: v["range"] <= v["battery_capacity"] / 12.0))],
    "axillary_crutches": [("min user height < max user height",
                           _c(lambda v: v["min_user_height"] < v["max_user_height"]))],
    "electronic_magnifier": [("min magnification < max magnification",
                              _c(lambda v: v["min_magnification"] < v["max_magnification"]))],
    "hearing_aid": [("max output > max gain",
                     _c(lambda v: v["max_output"] > v["max_gain"]))],
    "shower_chair": [("min seat height < max seat height",
                      _c(lambda v: v["min_seat_height"] < v["max_seat_height"]))],
    "portable_ramp": [("rise / length <= 0.35",
                       _c(lambda v: v["max_rise"] <= 0.35 * v["length"]))],
    "medication_dispenser": [("alarms per day <= compartments",
                              _c(lambda v: v["alarms_per_day"] <= v["compartments"]))],
}

SUBCATEGORIES = {
    # subcategory: (category, AbleNexus subcategory label, attributes, mix weight)
    "manual_wheelchair": ("mobility", "Manual wheelchairs",
                          ["weight", "max_user_weight", "seat_width"], 0.14),
    "power_wheelchair": ("mobility", "Powered wheelchairs",
                         ["weight", "battery_capacity", "range", "max_speed", "max_user_weight"], 0.08),
    "rollator": ("mobility", "Walking aids", ["weight", "max_user_weight", "seat_height"], 0.10),
    "axillary_crutches": ("mobility", "Walking aids",
                          ["weight", "min_user_height", "max_user_height", "max_user_weight"], 0.07),
    "electronic_magnifier": ("vision", "Magnification",
                             ["min_magnification", "max_magnification", "screen_size",
                              "battery_life", "weight"], 0.08),
    "braille_display": ("vision", "Braille", ["cells", "weight", "battery_life"], 0.06),
    "white_cane": ("vision", "Orientation and mobility", ["length", "weight", "segments"], 0.08),
    "hearing_aid": ("hearing", "Hearing aids", ["max_gain", "max_output", "battery_life"], 0.12),
    "speech_generating_device": ("communication", "Speech-generating devices",
                                 ["screen_size", "weight", "battery_life"], 0.06),
    "shower_chair": ("self_care", "Bathing and toileting",
                     ["max_user_weight", "weight", "min_seat_height", "max_seat_height"], 0.09),
    "portable_ramp": ("environment", "Ramps and access",
                      ["length", "weight", "load_capacity", "max_rise"], 0.06),
    "medication_dispenser": ("cognition", "Memory and routine support",
                             ["compartments", "alarms_per_day", "battery_life", "weight"], 0.06),
}

# Price bounds per unit in USD (physical/market plausibility, very wide).
PRICE_BOUNDS_USD = {
    "manual_wheelchair": (40, 15000), "power_wheelchair": (500, 80000), "rollator": (15, 3000),
    "axillary_crutches": (5, 800), "electronic_magnifier": (40, 8000), "braille_display": (300, 25000),
    "white_cane": (5, 600), "hearing_aid": (50, 12000), "speech_generating_device": (200, 40000),
    "shower_chair": (15, 3000), "portable_ramp": (30, 8000), "medication_dispenser": (10, 3000),
}

REQUIRED_FIELDS = ["name", "manufacturer", "category", "intended_use", "intended_users", "country"]
