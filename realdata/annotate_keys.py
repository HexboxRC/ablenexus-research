"""Gold attribute labels for real spec rows (hand-written by the annotator).

KEYMAP[(subcategory, raw_key)] = gold attribute, a 'min|max' pair for rows that state a
range covering two schema attributes, or 'other' for quantities outside the schema.
ROW_OVERRIDES handles rows whose meaning differs from other rows with the same key.
Variants of the same quantity (e.g. 'Total Weight' and 'Weight Without Foot Rests') are
all labelled with the schema attribute: either is an acceptable value for that attribute.
"""
W, MUW, SW = "weight", "max_user_weight", "seat_width"
O = "other"

K = {}
def put(sub, attr, *keys):
    for k in keys:
        K[(sub, k)] = attr

# ---------------- manual wheelchair ----------------
s = "manual_wheelchair"
put(s, W, "Product Weight", "Weight", "Total Weight", "Total weight", "Net Weight", "Assembled Weight",
    "Gesamtgewicht", "Weight of Chair", "Weight Without Rigging's", "Weight Without Riggings",
    "Weight Without Foot Rests", "Weight Inc Footrests", "Weight of Chair Without Foot Rests")
put(s, MUW, "Weight Capacity", "Weight capacity", "Max User Weight", "Max user Weight Capacity",
    "Max. Benutzergewicht", "Maximum User Weight support", "Maximum user weight", "User Weight",
    "User Weight Capacity", "Gewichtskapazität")
put(s, SW, "Seat Width", "Seat Width(s)", "Seat width", "Sitzbreite", "Seat Sizes")
# everything else in this subcategory is 'other' (dimensions, heights, wheel sizes, carry weight...)

# ---------------- power wheelchair ----------------
s = "power_wheelchair"
put(s, W, "Product Weight", "Total Weight", "Weight of Unit (assembled)", "Total Weight of Unit (assembled)",
    "Weight Without Batteries", "Complete Assembly (without batteries)", "Total Base Weight", "Component Weights")
put(s, MUW, "Weight Capacity", "Weight capacity", "Max User Weight", "Max Weight Capacity",
    "Maximum User Weight", "User Weight", "User Weight Capacity")
put(s, "range", "Range", "Max. Range", "Maximum Battery Range", "Maximum Range Per Charge", "Per-Charge Range",
    "Per-Charge Range3,6", "Operating Range", "Driving Range", "Drive Range", "Battery Range", "Travel Range",
    "Battery Charge Distance")
put(s, "max_speed", "Maximum Speed", "Maximum speed", "Maximum Speed3", "Max Speed", "Max. Speed", "Top Speed", "Speed")
put(s, "battery_capacity", "Watt Hours")

# ---------------- rollator ----------------
s = "rollator"
put(s, W, "Weight", "Product Weight", "Actual Product Weight", "Weight of Rollator", "Total Weight",
    "Eigengewicht", "Produktgewicht", "Product weight (Medium)")
put(s, MUW, "Weight Capacity", "Weight capacity", "Max user weight", "Maximum user weight", "Belastbarkeit", "User Weight")
put(s, "seat_height", "Seat Height", "Seat height", "Seat height (Medium)", "Seat To Floor Height", "Sitzhöhe")

# ---------------- crutches ----------------
s = "axillary_crutches"
put(s, W, "Weight", "Product Weight")
put(s, MUW, "Weight Capacity", "Weight Limit")
put(s, "min_user_height|max_user_height", "Patient Height Range", "Height Range", "User Height",
    "Approx. User Height", "Patient Height (Adult)")

# ---------------- magnifier ----------------
s = "electronic_magnifier"
put(s, "min_magnification|max_magnification", "Magnification", "Magnification Range", "magnification",
    "7 levels of magnification")
put(s, "screen_size", "Screen Size", "Screen", "Display", "LCD Display", "LCD Display Type",
    "Screen/Display Size", "screen/display size", "Screen size")
put(s, "battery_life", "Battery Life", "Battery life", "Battery Life (fully charged)", "Power Source", "power source")
put(s, W, "Weight", "Device Weight", "Device weight", "weight")

# ---------------- braille display ----------------
s = "braille_display"
put(s, "cells", "Braille cells", "Braille Cells", "Refreshable Braille cells", "Cell display capacity")
put(s, W, "Weight", "Device weight")
put(s, "battery_life", "Battery life", "Battery Life", "Battery autonomy")

# ---------------- white cane ----------------
s = "white_cane"
put(s, "length", "Length", "Length Options", "Lengths Available", "Available Lengths")
put(s, W, "Weight")
put(s, "segments", "Sections", "Number of Sections")

# ---------------- hearing aid ----------------
s = "hearing_aid"
put(s, "max_output", "Output sound pressure level (Maximum)", "OSPL90 Peak (2CC Coupler)")
put(s, "max_gain", "Acoustic gain (Maximum)", "Full-on Gain Peak")
put(s, "battery_life", "Expected operating time", "Expected Operating Time", "Battery Life", "Battery life",
    "Wearing time per charge")

# ---------------- SGD ----------------
s = "speech_generating_device"
put(s, "screen_size", "Display Size", "Screen")
put(s, W, "Weight")
put(s, "battery_life", "Battery Life", "Battery Run Time", "Battery life")

# ---------------- shower chair ----------------
s = "shower_chair"
put(s, MUW, "Weight Capacity")
put(s, W, "Product Weight")
put(s, "min_seat_height|max_seat_height", "Seat Height Range", "Adjustable Seat Height", "Height Adjustment Range",
    "Seat Height")

# ---------------- portable ramp ----------------
s = "portable_ramp"
put(s, "length", "Length", "Ramp Lengths", "Usable Size", "Usable size")
put(s, W, "Weight", "5' Standard Weight", "6' Standard Weight", "8' Standard Weight")
put(s, "load_capacity", "Weight Capacity", "Weight capacity", "Maximum Capacity")
put(s, "max_rise", "Maximum Rise", "Height Accommodation")

# ---------------- medication dispenser ----------------
s = "medication_dispenser"
put(s, "compartments", "Compartments")
put(s, "alarms_per_day", "Doses Per Day", "Maximum Doses per Day", "Reminder Alarms", "Daily Alarms", "Alarms",
    "Dosage Options", "Daily Scheduling Times")
put(s, W, "Weight")

KEYMAP = K

# Row-level overrides: (listing product_name substring, raw_key) -> label
ROW_OVERRIDES = {
    ("LiveFine Automatic Pill Dispenser with Clear Lid", "Capacity"): "compartments",   # '28 ... slots'
    ("Usable Size", "Usable Size"): None,  # placeholder, not used
}
