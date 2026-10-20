from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score


def detection(y: np.ndarray, flag: np.ndarray, score: np.ndarray | None = None) -> dict:
    y = y.astype(bool)
    f = flag.astype(bool)
    tp = int((y & f).sum()); fp = int((~y & f).sum())
    fn = int((y & ~f).sum()); tn = int((~y & ~f).sum())
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    out = dict(precision=p, recall=r, f1=2 * p * r / max(1e-12, p + r),
               fpr=fp / max(1, fp + tn),
               # share of listings that would pass as "Level 1" but are defective
               leak=fn / max(1, fn + tn), tp=tp, fp=fp, fn=fn, tn=tn)
    if score is not None and len(np.unique(score)) > 2:
        out["auroc"] = roc_auc_score(y, score)
        out["auprc"] = average_precision_score(y, score)
    else:
        out["auroc"] = roc_auc_score(y, f.astype(float))
        out["auprc"] = average_precision_score(y, f.astype(float))
    return out


def per_defect_recall(L: pd.DataFrame, flag: np.ndarray, types: list[str]) -> dict:
    single = L["defects"].map(len) == 1
    out = {}
    f = pd.Series(flag, index=L.index)
    for t in types:
        m = single & L["defects"].map(lambda d: d[0] == t if d else False)
        out[t] = float(f[m].mean()) if m.any() else float("nan")
        out[t + "_n"] = int(m.sum())
    return out


def bootstrap_f1_diff(y, fa, fb, n=1000, seed=0):
    """Paired bootstrap CI for F1(a) - F1(b) over listings."""
    rng = np.random.default_rng(seed)
    y = y.astype(bool); fa = fa.astype(bool); fb = fb.astype(bool)
    N = len(y)

    def f1(yy, ff):
        tp = (yy & ff).sum(); fp = (~yy & ff).sum(); fn = (yy & ~ff).sum()
        return 2 * tp / max(1, 2 * tp + fp + fn)
    d = np.empty(n)
    for i in range(n):
        ix = rng.integers(0, N, N)
        d[i] = f1(y[ix], fa[ix]) - f1(y[ix], fb[ix])
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
