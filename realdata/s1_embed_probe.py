"""Probe: would an embedding dot product beat the alias-list score in S1?

Not a paper result. Thresholds are chosen on the development split and applied
once to test, so the test numbers are an estimate of what a semantic S1 buys.

Three scorers, all assigning a row to argmax attribute if score >= threshold:
  lexical    the current S1 score (0.4J+0.3C+0.3R, component penalty, 0.62)
  embed      max cosine between the key and the attribute's seed alias texts
  hybrid     max(lexical, embed) -- embeddings only add candidates
Scored per row: correct / unmapped / wrong attribute, plus false mappings of
non-schema rows.
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import spacy

sys.path.insert(0, "..")
from atsim import pipeline as P  # noqa: E402
from atsim.schema import ATTRS, SEED_ALIASES, SUBCATEGORIES  # noqa: E402
import real_eval as R  # noqa: E402

warnings.filterwarnings("ignore")
nlp = spacy.load("en_core_web_md")


NORMALISE = True


def vec(texts):
    V = np.array([nlp(t.replace("_", " ")).vector for t in texts], dtype=float)
    if not NORMALISE:
        return V                      # raw dot product (magnitude kept)
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.where(n == 0, 1, n)


def attr_bank():
    """One matrix of alias vectors per attribute (attribute name + its seed aliases)."""
    bank = {}
    for a in ATTRS:
        texts = [a.replace("_", " ")] + list(SEED_ALIASES.get(a, []))
        bank[a] = vec(texts)
    return bank


BANK = attr_bank()


def embed_scores(keys, allowed):
    """max cosine of each key against each allowed attribute's alias vectors."""
    K = vec(list(keys))
    out = np.zeros((len(keys), len(allowed)))
    for j, a in enumerate(allowed):
        out[:, j] = (K @ BANK[a].T).max(axis=1)
    return out


def lexical_scores(keys, allowed):
    out = np.zeros((len(keys), len(allowed)))
    for i, k in enumerate(keys):
        for j, a in enumerate(allowed):
            out[i, j] = P.key_score(P.norm_key(k), a)
    return out


def run(split, th_lex=0.62, th_emb=0.62):
    L, S = R.load()
    sp = pd.read_csv("split.csv")
    L = L.merge(sp[["listing_id", "split"]])
    ids = set(L[L.split == split].listing_id)
    S = S[S.listing_id.isin(ids)].reset_index(drop=True)
    sub = L.set_index("listing_id")["declared_subcategory"]
    rows = []
    for lid, g in S.groupby("listing_id"):
        allowed = list(SUBCATEGORIES[sub[lid]][2])
        keys = list(g.raw_key)
        lx = lexical_scores(keys, allowed)
        em = embed_scores(keys, allowed)
        for i, (_, r) in enumerate(g.iterrows()):
            rows.append(dict(gold=r.gold_attr, key=r.raw_key,
                             lex_a=allowed[int(lx[i].argmax())], lex_s=lx[i].max(),
                             emb_a=allowed[int(em[i].argmax())], emb_s=em[i].max(),
                             hyb_a=allowed[int(np.maximum(lx[i], em[i] * 1.0).argmax())],
                             hyb_s=max(lx[i].max(), em[i].max())))
    d = pd.DataFrame(rows)
    d["schema"] = d.gold != "other"
    out = []
    for name, th in [("lexical", th_lex), ("embed", th_emb), ("hybrid", None)]:
        if name == "hybrid":
            hit = (d.lex_s >= th_lex) | (d.emb_s >= th_emb)
            pred = np.where(d.lex_s >= th_lex, d.lex_a, np.where(d.emb_s >= th_emb, d.emb_a, None))
        else:
            hit = d[f"{name[:3]}_s"] >= th
            pred = np.where(hit, d[f"{name[:3]}_a"], None)
        ok = np.array([p is not None and p in str(g).split("|") for p, g in zip(pred, d.gold)])
        sch = d.schema.values
        out.append(dict(scorer=name, split=split, n_schema=int(sch.sum()), correct=int(ok[sch].sum()),
                        unmapped=int((~hit.values & sch).sum()),
                        wrong=int((hit.values & sch & ~ok).sum()),
                        n_other=int((~sch).sum()), false_mapped=int((hit.values & ~sch).sum())))
    return pd.DataFrame(out), d


if __name__ == "__main__":
    for th in [0.55, 0.6, 0.65, 0.7, 0.75, 0.8]:
        t, _ = run("dev", th_emb=th)
        e = t[t.scorer == "embed"].iloc[0]
        print(f"dev tau_emb={th}: correct {e.correct}/{e.n_schema} unmapped {e.unmapped} wrong {e.wrong} "
              f"false-mapped {e.false_mapped}/{e.n_other}")
    print()
    best = float(sys.argv[1]) if len(sys.argv) > 1 else 0.7
    for split in ["dev", "test"]:
        t, d = run(split, th_emb=best)
        print(t.to_string(index=False))
        if split == "test":
            d.to_csv("s1_embed_probe_test.csv", index=False)
