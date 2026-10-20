"""Append verbatim extraction records: python add.py <subcategory> <seller_type> <country> <currency> <url> <<< JSON"""
import json, sys, datetime
sub, stype, country, cur, url = sys.argv[1:6]
rec = json.loads(sys.stdin.read())
rec.update(subcategory=sub, seller_type=stype, country=country, currency=cur, source_url=url,
           retrieved=datetime.date.today().isoformat())
with open("raw_listings.jsonl", "a") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print("n =", sum(1 for _ in open("raw_listings.jsonl")))
