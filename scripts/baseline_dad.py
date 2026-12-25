"""Milestone 1: random forest on DroneAudioDataset, random vs grouped splits.

Same clips, features and model in every row; only the split changes.
"""
import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, KFold

from ml_project import data
from ml_project.features import FULL_NAMES, full_features
from ml_project.metrics import evaluate, summarize


def strict_folds(t, seed=0):
    """Hold out one whole drone recording family at a time, with an equal
    share of background sources. Only three families exist, so three folds.

    mixed_* drone files contain ESC-50 clips, so any training clip that shares
    a background recording with the test fold is removed from training."""
    drone = sorted(t.session[t.label == 1].unique())
    back = np.random.default_rng(seed).permutation(sorted(t.session[t.label == 0].unique()))
    fold = {s: i for i, s in enumerate(drone)} | {s: i % len(drone) for i, s in enumerate(back)}
    f = t.session.map(fold).to_numpy()
    own = [({x for x in p.split("|") if x} | ({c} if c.startswith("esc:") else set()))
           for p, c in zip(t.noise_parents, t.session)]
    out = []
    for k in range(len(drone)):
        te = np.flatnonzero(f == k)
        heard = set().union(*(own[i] for i in te))
        tr = [i for i in np.flatnonzero(f != k) if not own[i] & heard]
        assert not set().union(*(own[i] for i in tr)) & heard
        out.append((np.array(tr), te))
    return out


def main():
    t, a, dropped = data.build(data.iter_dad())
    data.save("dad", t, a)
    print("dropped:", dropped)
    t, a = data.load("dad")
    y = t.label.to_numpy()
    print(t.groupby("label").agg(clips=("clip_id", "size"), naive=("naive_group", "nunique"),
                                 sessions=("session", "nunique")))
    F = np.vstack(Parallel(-1)(delayed(full_features)(x) for x in data.to_float(a)))
    np.save(data.PROCESSED / "dad_features.npy", F)
    splits = {
        "Random clips": list(KFold(5, shuffle=True, random_state=0).split(F)),
        "Published grouping": list(GroupKFold(5, shuffle=True, random_state=0).split(F, y, t.naive_group)),
        "Strict grouping": strict_folds(t),
    }
    for tr, te in splits["Strict grouping"]:
        assert not set(t.session[tr]) & set(t.session[te])
    out = {}
    for feats, X in (("MFCC-only", F[:, :40]), ("Full baseline", F)):
        for split, folds in splits.items():
            res = []
            for tr, te in folds:
                rf = RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=0)
                res.append(evaluate(y[te], rf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1], False))
            print(f"\n{feats} | {split}")
            out[f"{feats} | {split}"] = {"summary": summarize(res), "folds": res}
    rf = RandomForestClassifier(300, class_weight="balanced", n_jobs=-1, random_state=0).fit(F, y)
    top = np.argsort(-rf.feature_importances_)[:8]
    print("\ntop features:", [(FULL_NAMES[i], round(float(rf.feature_importances_[i]), 3)) for i in top])
    (data.ROOT / "results" / "baseline_dad.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
