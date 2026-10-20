"""Build the real-world corpus (listings + spec rows) from raw_listings.jsonl.

Deterministic, documented preprocessing (no values are edited):
  * spec rows whose value contains no digit are dropped (non-quantitative);
  * administrative rows (warranty, HCPCS/Medicare codes, SKU/model/UPC/item numbers) are dropped;
  * price_min / price_max are the smallest / largest currency amounts found in the
    verbatim price text, kept as the verbatim substrings;
  * intended_use / intended_users are not published on retail pages and are set to a
    placeholder so that completeness checks are not triggered (excluded from evaluation).
"""
import json, re
import pandas as pd
import sys
sys.path.insert(0, "..")
from atsim.schema import SUBCATEGORIES
from atsim.pipeline import parse_number

ADMIN = re.compile(r"warrant|hcpcs|medicare|sku|model|upc|item|code|art\.?nr|artikel", re.I)
AMOUNT = re.compile(r"(?:[$£€₹]|A\$|CAD\s?\$|KSh\s?)?\s?\d[\d.,  ]*\d(?:,-)?|\d")

def price_tokens(t):
    if not t:
        return []
    out = []
    t = re.sub(r"(?i)(you\s+)?save:?\s*\$?[\d,.]+", " ", t)
    for m in re.finditer(r"((?:A\$|CAD \$|[$£€₹])\s?\d[\d,.]*\d|\d[\d .,]*\d\s?(?:€|kr)|\d[\d,.]*,-\s?€)", t):
        tok = m.group(0).strip()
        v, _ = parse_number(tok.replace(",-", ""))
        if v is not None and v > 5:
            out.append((v, tok))
    return out

rows, specs = [], []
for i, line in enumerate(open("raw_listings.jsonl")):
    r = json.loads(line)
    sub = r["subcategory"]
    toks = price_tokens(r.get("price_text") or "")
    pmin = min(toks)[1] if toks else ""
    pmax = max(toks)[1] if toks else ""
    rows.append(dict(listing_id=i, name=r["product_name"] or "", manufacturer=r.get("manufacturer") or "",
                     seller=r.get("seller") or "", seller_type=r["seller_type"], country=r["country"],
                     currency=r["currency"], price_text=r.get("price_text") or "", price_min=pmin, price_max=pmax,
                     category=SUBCATEGORIES[sub][0], declared_subcategory=sub, subcategory=sub,
                     intended_use="n/a (not collected)", intended_users="n/a (not collected)",
                     source_url=r["source_url"], retrieved=r["retrieved"]))
    for k, v in (r.get("specs") or []):
        if v is None or not re.search(r"\d", str(v)) or ADMIN.search(k):
            continue
        specs.append(dict(listing_id=i, raw_key=k, raw_value=str(v), raw_unit=""))
L = pd.DataFrame(rows); S = pd.DataFrame(specs)
L.to_csv("real_listings.csv", index=False); S.to_csv("real_specs.csv", index=False)
print(len(L), "listings;", len(S), "spec rows;", L.declared_subcategory.value_counts().to_dict())
print(L.country.value_counts().to_dict()); print(L.currency.value_counts().to_dict())
print(L[["price_text","price_min","price_max"]].head(40).to_string())
