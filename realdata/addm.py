"""Append many records; each stdin line: JSON with keys sub, stype, country, cur, url, rec"""
import json, sys, datetime
n = 0
with open("raw_listings.jsonl", "a") as f:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        rec = d["rec"]
        rec.update(subcategory=d["sub"], seller_type=d["stype"], country=d["country"], currency=d["cur"],
                   source_url=d["url"], retrieved=datetime.date.today().isoformat())
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); n += 1
print("added", n, "total", sum(1 for _ in open("raw_listings.jsonl")))
