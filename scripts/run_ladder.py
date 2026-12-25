"""Model ladder and augmentation ablation with whole drone sources held out.

    uv run python scripts/run_ladder.py [--only NAME ...]

Per fold: train on 4 folds, choose thresholds on separate calibration
background, then score the held-out sources once. Results are averaged over
the ten drone sources, so a big source counts no more than a small one.
"""
import argparse
import json
import time

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold

from ml_project import data
from ml_project.augment import ALL
from ml_project.features import full_features
from ml_project.metrics import calibrate_threshold, evaluate, rates_at
from ml_project.models import ASTDetector, CNNDetector, predict, train
from ml_project.pool import FOLDS

RESULTS = data.ROOT / "results"
SCORES = data.PROCESSED / "scores"


def source_weights(t):
    """Equal weight per drone source; background clips count equally."""
    n = t.groupby(["label", "source"]).source.transform("size")
    return np.where(t.label == 1, 1 / n, 1.0)


def rf_features(audio):
    path = data.PROCESSED / "pool_features.npy"
    if path.exists() and len(np.load(path, mmap_mode="r")) == len(audio) \
            and path.stat().st_mtime > (data.PROCESSED / "pool.npy").stat().st_mtime:
        return np.load(path)

    def one(c):
        x = data.to_float(c)
        x = x - x.mean()
        return full_features(x * 0.05 / max(np.sqrt((x ** 2).mean()), 1e-5))
    F = np.vstack(Parallel(-1)(delayed(one)(c) for c in audio))
    np.save(path, F)
    return F


def fit_score(kind, which, seed, t, audio, tr, score_idx, save=None):
    y, w = t.label.to_numpy(), source_weights(t.iloc[tr])
    if kind == "rf":
        F = rf_features(audio)
        w = np.where(y[tr] == 1, w / w[y[tr] == 1].sum(), w / w[y[tr] == 0].sum())
        rf = RandomForestClassifier(500, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        return rf.fit(F[tr], y[tr], sample_weight=w * len(tr)).predict_proba(F[score_idx])[:, 1]
    if kind == "cnn":
        m = train(CNNDetector(), audio[tr], y[tr], which, epochs=12, lr=2e-3, seed=seed, weights=w)
    else:
        m = train(ASTDetector(), audio[tr], y[tr], which, epochs=3, lr=3e-5, batch=32, seed=seed, weights=w)
    if save:
        torch.save(m.state_dict(), save)
    return predict(m, audio[score_idx])


def per_source(t, scores, test, cal):
    """One row per held-out drone source, against that fold's background."""
    y = t.label.to_numpy()
    out = {}
    for s in t.source[test][y[test] == 1].unique():
        i = test[(y[test] == 0) | (t.source.to_numpy()[test] == s)]
        r = evaluate(y[i], scores[i], verbose=False)
        for fa in (0.01, 0.05):
            r[f"cal_pd{fa:.0%}"], r[f"cal_fpr{fa:.0%}"] = rates_at(
                y[i], scores[i], calibrate_threshold(scores[cal], fa))
        out[s] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t, audio = data.load("pool")
    audio = np.asarray(audio)
    fold, y = t.fold.to_numpy(), t.label.to_numpy()
    cal = np.flatnonzero(fold == -1)
    runs = {
        "RF": ("rf", (), 1),
        "CNN": ("cnn", (), 3),
        "CNN + pitch": ("cnn", ("pitch",), 3),
        "CNN + noise": ("cnn", ("noise",), 3),
        "CNN + mic": ("cnn", ("mic",), 3),
        "CNN + mask": ("cnn", ("mask",), 3),
        "CNN + all": ("cnn", ALL, 3),
        "AST": ("ast", (), 1),
        "AST + all": ("ast", ALL, 1),
        "RF, random split": ("rf", (), 1),
        "CNN, random split": ("cnn", (), 1),
    }
    SCORES.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"ladder{args.tag}.json"
    results = json.loads(path.read_text()) if path.exists() and args.only else {}
    for name, (kind, which, seeds) in runs.items():
        if args.only and name not in args.only:
            continue
        t0, seed_runs = time.time(), []
        for seed in range(seeds):
            scores = np.full(len(t), np.nan)
            res = {}
            if "random" in name:       # deliberately leaky comparison
                pool = np.flatnonzero(fold >= 0)
                splits = [(pool[a], pool[b]) for a, b in KFold(5, shuffle=True, random_state=0).split(pool)]
            else:
                splits = [(np.flatnonzero((fold >= 0) & (fold != k)), np.flatnonzero(fold == k))
                          for k in range(len(FOLDS))]
            parts = []
            for k, (tr, te) in enumerate(splits):
                s = np.full(len(t), np.nan)
                idx = np.r_[te, cal]
                # Keep the augmented AST folds: they are the distillation teachers.
                save = data.PROCESSED / f"teacher_fold{k}.pt" if name == "AST + all" else None
                s[idx] = fit_score(kind, which, seed, t, audio, tr, idx, save)
                scores[te] = s[te]
                parts.append(per_source(t, s, te, cal))
            for s in sorted({s for p in parts for s in p}):
                rows = [p[s] for p in parts if s in p]
                res[s] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            seed_runs.append(res)
            np.save(SCORES / f"{name.replace(' ', '_').replace(',', '')}_s{seed}.npy", scores)
        src = {s: {k: float(np.mean([r[s][k] for r in seed_runs])) for k in seed_runs[0][s]} for s in seed_runs[0]}
        summ = {k: [float(f([v[k] for v in src.values()])) for f in (np.mean, np.min, np.max)]
                for k in next(iter(src.values()))}
        # Spread of the headline mean over training seeds: the noise floor.
        sd = float(np.std([np.mean([v["pd1"] for v in r.values()]) for r in seed_runs]))
        results[name] = {"summary": summ, "sources": src, "seeds": seeds, "seed_sd_pd1": sd}
        path.write_text(json.dumps(results, indent=2))
        print(f"{name:18s} AUC {summ['auc'][0]:.3f} [{summ['auc'][1]:.3f}]  "
              f"Pd1 {summ['pd1'][0]:.3f} [{summ['pd1'][1]:.3f}-{summ['pd1'][2]:.3f}] sd {sd:.3f}  "
              f"Pd5 {summ['pd5'][0]:.3f}  frozen1%: Pd {summ['cal_pd1%'][0]:.3f} "
              f"FPR {summ['cal_fpr1%'][0]:.3f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
