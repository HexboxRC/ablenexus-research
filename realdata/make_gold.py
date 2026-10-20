import json, pandas as pd
from annotate_keys import KEYMAP, ROW_OVERRIDES
from annotate_values import gold, MANUAL
L = pd.read_csv('real_listings.csv'); S = pd.read_csv('real_specs.csv').merge(L[['listing_id','declared_subcategory','name']])
def lab(r):
    for (nm,k),v in ROW_OVERRIDES.items():
        if v and nm in r['name'] and k == r.raw_key: return v
    return KEYMAP.get((r.declared_subcategory, r.raw_key), 'other')
S['gold_attr'] = S.apply(lab, axis=1)
S['gold_values'] = [json.dumps(MANUAL.get((r.listing_id, r.raw_key)) or (gold(r.gold_attr, r.raw_value) if r.gold_attr != 'other' else {}))
                    for r in S.itertuples()]
S.drop(columns=['name']).to_csv('real_specs_gold.csv', index=False)
print(S.gold_attr.ne('other').sum(), 'schema rows annotated')
