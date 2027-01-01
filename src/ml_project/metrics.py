"""Detection metrics and session-grouped evaluation."""
import numpy as np


def pd_at_fa(labels, scores, fa):
    """Detection probability at the last ROC point with FPR <= `fa`.

    This summarizes a test ROC curve. It is not an independently calibrated
    operating point: use `calibrate_threshold` + `rates_at` for that.
    """
    from sklearn.metrics import roc_curve
    # Keep every point: dropping "collinear" ones can skip the last FPR <= fa.
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return float(tpr[np.searchsorted(fpr, fa, side="right") - 1])


def evaluate(labels, scores, verbose=True):
    """Print AUC, Pd@1% FA and Pd@5% FA, and return them as a dict."""
    from sklearn.metrics import roc_auc_score
    r = {"auc": float(roc_auc_score(labels, scores)),
         "pd1": pd_at_fa(labels, scores, 0.01),
         "pd5": pd_at_fa(labels, scores, 0.05)}
    if verbose:
        print(f"AUC {r['auc']:.3f}  Pd@1%FA {r['pd1']:.3f}  Pd@5%FA {r['pd5']:.3f}")
    return r


def summarize(folds):
    """Print and return {metric: (mean, min, max)} over per-fold dicts."""
    out = {}
    for k in folds[0]:
        v = [f[k] for f in folds]
        out[k] = (float(np.mean(v)), float(np.min(v)), float(np.max(v)))
        print(f"{k}: mean {out[k][0]:.3f} [{out[k][1]:.3f}-{out[k][2]:.3f}]")
    return out


def evaluate_grouped(model, X, y, groups, n_splits=5):
    """Honest evaluation: GroupKFold by session.

    A fresh clone is fitted on each fold's training part and scored on its
    held-out sessions. Returns the per-fold dicts and prints mean and spread.
    """
    from sklearn.base import clone
    from sklearn.model_selection import GroupKFold
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    folds = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = clone(model).fit(X[tr], y[tr])
        folds.append(evaluate(y[te], m.predict_proba(X[te])[:, 1]))
    summarize(folds)
    return folds


def calibrate_threshold(background_scores, fa):
    """Lowest threshold whose false-alarm rate on background audio is <= `fa`.

    A clip fires when score >= threshold. Use only calibration recordings,
    never test ones.
    """
    s = np.sort(np.asarray(background_scores, dtype=np.float64))[::-1]
    if len(s) == 0:
        raise ValueError("no background scores to calibrate on")
    allowed = int(np.floor(fa * len(s) + 1e-9))
    if allowed >= len(s):
        return float(s[-1])
    # Just above the first score that must stay quiet (handles ties).
    return float(np.nextafter(s[allowed], np.inf))


def rates_at(labels, scores, threshold):
    """Actual (Pd, FPR) at a frozen threshold."""
    labels, fired = np.asarray(labels), np.asarray(scores) >= threshold
    return float(fired[labels == 1].mean()), float(fired[labels == 0].mean())
