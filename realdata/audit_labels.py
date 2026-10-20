"""Gold entity identity and audit labels for the real corpus (annotator judgement, with evidence).

AUDIT label meanings
  DEFECT     a schema attribute (weight, capacity, range, speed, magnification, length,
             battery life, ...) is internally inconsistent, mis-converted, or differs by
             >10% from the manufacturer's own published value for the same product;
  DEFECT_OOS the same kind of error, but only in a field outside the verification schema
             (e.g. carry weight, turning radius, product title);
  CONFLICT   differs by >10% from another seller's listing of the same product, with no
             manufacturer source to decide which is right;
  CLEAN      none of the above found.
"""
ENTITY = {}
def ent(name, *ids):
    for i in ids:
        ENTITY[i] = name

ent("drive_cruiser_iii", 0, 1, 2, 96, 97); ent("invacare_tracer_ex2", 3, 4, 98, 99); ent("karman_lt980", 5, 6)
ent("pride_jazzy_select6_2.0", 7, 10); ent("pride_jazzy_select6", 8, 9, 11)
ent("pride_jazzy_air2", 12, 13, 14, 126, 134, 135); ent("golden_compass_sport", 15, 16, 17, 18, 127)
ent("esteem_eclipse", 19); ent("drive_enigma", 20, 25); ent("days_swift", 21); ent("karma_sparrow2", 22, 26)
ent("drive_ultralight_uk", 23); ent("ugo_esteem", 24); ent("drive_nitro_hd", 27); ent("drive_nitro", 28, 29)
ent("hugo_explore", 30, 31, 32); ent("topro_olympos", 33, 34, 38, 109, 110); ent("medline_empower", 35, 36, 37)
ent("medline_crutch_tall", 39); ent("generic_crutch_tall", 40); ent("bellevue_crutch", 41)
ent("drive_crutch_adult", 114, 115); ent("drive_crutch_universal", 116)
ent("humanware_explore5", 42, 43, 44, 125); ent("ev_pebble_hd", 45, 46); ent("eschenbach_visolux_hd", 53, 54, 55)
ent("brailliant_bi40x", 47, 48, 49); ent("focus40_5g", 50, 51, 52); ent("orbit_reader20", 56, 57, 58)
ent("mantis_q40", 59, 60, 61, 62); ent("ambutech_graphite_folding", 63, 64, 65)
ent("rnib_slimline", 128); ent("ambutech_rollingball", 129); ent("ambutech_nojab5", 130)
ent("td_i13", 66, 67); ent("td_i16", 68, 133); ent("accent_1000", 95, 131, 132)
ent("ez_suitcase_as_2ft", 69); ent("ez_suitcase_as_3ft", 70); ent("ez_suitcase_as_4ft", 71); ent("ez_suitcase_as_6ft", 72)
ent("ez_suitcase_sf_8ft", 73, 78); ent("ez_suitcase_sf_mixed", 74); ent("ez_suitcase_sf_2ft", 75)
ent("ez_suitcase_sf_3ft", 76); ent("ez_suitcase_sf_5ft", 77); ent("pvi_reach", 82)
ent("pvi_multifold_5ft", 83); ent("pvi_multifold_6ft", 84); ent("pvi_multifold_8ft", 85)
ent("drive_premium_shower", 79, 80); ent("drive_deluxe_shower", 81); ent("medline_shower_g2100", 117, 118)
ent("medline_bariatric_g2102", 119); ent("medline_bariatric_hhcs", 120)
for i, v in zip(range(86, 90), ["S", "M", "P", "UP"]):
    ent(f"phonak_audeo_l312_{v}", i)
ent("phonak_lumity_rechargeable", 90)
for i, v in zip(range(103, 107), ["60", "85", "100", "105"]):
    ent(f"oticon_real_minirite_r_{v}", i)
ent("jabra_enhance_select300", 107, 108); ent("epill_medsmart", 91); ent("mobi_dispenser", 92)
ent("livefine_9dose", 93, 100, 101); ent("medacube", 94); ent("livefine_6dose", 102)
ent("invacare_action2ng", 111, 112); ent("karma_s_ergo_305", 113, 121, 122, 123, 124)

AUDIT = {
    # DEFECT (schema attributes)
    37: ("DEFECT", "weight 17 lbs vs 23 lbs on manufacturer page (listing 36)"),
    14: ("DEFECT", "weight without batteries 181 lbs vs 202 lbs on manufacturer spec sheet (listing 12)"),
    16: ("DEFECT", "max speed 4.5 mph vs 4 mph on manufacturer page (listing 15)"),
    45: ("DEFECT", "magnification 1.25x-13.5x vs 4.5x-20x in manufacturer manual (listing 46)"),
    129: ("DEFECT", "length '105cm (54 inches)': 54 in = 137 cm, internal unit-conversion error"),
    74: ("DEFECT", "weight 47 lbs belongs to the 8-ft variant while price 'Starting at $155' is the 2-ft variant"),
    131: ("DEFECT", "battery life 9-10 h vs 8-9 h on manufacturer store (listing 95)"),
    132: ("DEFECT", "battery life 9-10 h vs 8-9 h on manufacturer store (listing 95)"),
    40: ("DEFECT", "required field missing: manufacturer not stated"),
    41: ("DEFECT", "required field missing: manufacturer not stated"),
    # DEFECT_OOS (non-schema fields only)
    5: ("DEFECT_OOS", "title '13 lbs*' while spec table says 24 lbs"),
    24: ("DEFECT_OOS", "carry weight 'Under 10 KG' but weight without footrests 12.6 kg"),
    19: ("DEFECT_OOS", "overall width pairs 25\"/66cm and 23\"/63cm do not correspond"),
    23: ("DEFECT_OOS", "carry weight 12-14 kg exceeds total weight 13 kg"),
    39: ("DEFECT_OOS", "sold as 'Adult Size' but user-height range 5'10\"-6'6\" is the tall-adult size"),
    61: ("DEFECT_OOS", "width 19 cm vs 29 cm on other listings of the same device"),
    109: ("DEFECT_OOS", "'Gesamthoehe' (overall height) repeats the handle-height range"),
    126: ("DEFECT_OOS", "turning radius given twice with different values (23.25\" and 24.25\")"),
    134: ("DEFECT_OOS", "'Ground Clearance Front 152mm (6\")' is the caster size"),
    # CONFLICT (no manufacturer source)
    22: ("CONFLICT", "weight 12.4 kg vs approx. 10 kg (listing 26)"),
    26: ("CONFLICT", "weight approx. 10 kg vs 12.4 kg (listing 22)"),
    66: ("CONFLICT", "battery up to 9 h vs 6.5 h (listing 67)"),
    67: ("CONFLICT", "battery 6.5 h vs up to 9 h (listing 66)"),
    68: ("CONFLICT", "battery 6.5 h vs up to 8 h (listing 133)"),
    133: ("CONFLICT", "battery up to 8 h vs 6.5 h (listing 68)"),
    135: ("CONFLICT", "total weight 104.5 kg matches neither 91.5 kg (no batteries) nor ~120 kg (with)"),
    79: ("CONFLICT", "product weight 11.5 lbs vs 10 lbs (listing 80)"),
    80: ("CONFLICT", "product weight 10 lbs vs 11.5 lbs (listing 79)"),
}

def audit_label(i):
    return AUDIT.get(i, ("CLEAN", ""))
