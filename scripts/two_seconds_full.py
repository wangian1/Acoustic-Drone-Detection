"""The full two-second model: taught by AST, INT8, tested on hidden sources.

Same recipe as the live model apart from the clip length. AST hears one-second
clips, so the teacher's score is the mean over the two halves. Measure: share
of drone time in alert at 3 false alerts per hour, three copies averaged, five
seconds of memory, against the live setup's fold models. Fixed beforehand:
final models are trained only if the gain is at least 0.03.

Needs scripts/two_seconds.py and scripts/average_small.py. Resumable.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402
import two_seconds as w  # noqa: E402

from ml_project import data, extra, pool  # noqa: E402
from ml_project.augment import ALL  # noqa: E402
from ml_project.deploy import OnnxDetector, export  # noqa: E402
from ml_project.models import YamnetDetector, train  # noqa: E402

SR, SEEDS, MIN_GAIN = data.SR, (0, 1, 2), 0.03
FINAL = [f"models/drone_2s_s{s}" for s in SEEDS]


class Halves(torch.nn.Module):
    def __init__(self, paths):
        super().__init__()
        self.net = a.Teachers(paths)

    def forward(self, x):
        n = x.shape[1] // 2
        return (self.net(x[:, :n]) + self.net(x[:, n:])) / 2


def folder(k, s):
    return data.PROCESSED / f"export_2s_fold{k}_s{s}"


def fit(tt, x, teacher, seed, out):
    y = tt.label.to_numpy()
    m = train(YamnetDetector(), x, y, ALL, epochs=a.PICK.epochs, lr=a.PICK.lr, seed=seed,
              weights=a.source_weights(tt), teacher=teacher)
    rng = np.random.default_rng(0)
    export(m, out, x[np.r_[rng.choice(np.flatnonzero(y == 1), 100), rng.choice(np.flatnonzero(y == 0), 100)]])
    torch.save(m.state_dict(), out / "model.pt")          # written last: marks the copy as finished
    print("trained", out.name, flush=True)


def onnx_logits(folders, clips):
    dets = [OnnxDetector(f) for f in folders]
    return np.array([[d.logit(c / 32768) for c in clips] for d in dets], np.float32)


def background(folders, tau, L):
    """(clips, models, windows) logits on TAU Mobile."""
    def part(lo, hi):
        return np.stack([onnx_logits_cached(folders, w.cut(np.asarray(tau[i]), L)) for i in range(lo, hi)])
    n = np.linspace(0, len(tau), 61).astype(int)
    return np.concatenate(Parallel(data.WORKERS)(delayed(part)(i, j) for i, j in zip(n, n[1:])))


_DETS = {}


def onnx_logits_cached(folders, clips):
    key = tuple(map(str, folders))
    if key not in _DETS:
        _DETS[key] = [OnnxDetector(f) for f in folders]
    return np.array([[d.logit(c / 32768) for c in clips] for d in _DETS[key]], np.float32)


def compare(tau, streams):
    out, bg, dr = {}, {}, {}
    for L, where in ((1, a.folder), (2, folder)):
        for k in range(5):
            fs = [where(k, s) for s in SEEDS]
            cache = w.OUT / f"full_bg_L{L}_{k}.npy"
            if not cache.exists():
                np.save(cache, background(fs, tau, L))
            bg[L, k] = np.load(cache)
        for s, xs in streams.items():
            fs = [where(pool.SOURCE_FOLD[s], q) for q in SEEDS]
            dr[L, s] = [onnx_logits(fs, w.cut(x, L)) for x, _ in xs]
    for target, (group, sets) in itertools.product(a.PER_HOUR + (15,), (("average of 3", [[0, 1, 2]]), ("one copy", [[0], [1], [2]]))):
        tab = {}
        for L in (1, 2):
            tab[L] = {}
            for s, xs in streams.items():
                v = []
                for g in sets:
                    thr = a.threshold(w.smooth(bg[L, pool.SOURCE_FOLD[s]][:, g].mean(1), L), target)
                    hit = []
                    for (_, c), z in zip(xs, dr[L, s]):
                        on = w.smooth(z[g].mean(0), L) >= thr
                        hit.append(on if c is None else on[np.abs(np.arange(len(on)) + 4.5 - c) <= 6.6])
                    v.append(np.concatenate(hit).mean())
                tab[L][s] = float(np.mean(v))
        m = {L: float(np.mean(list(v.values()))) for L, v in tab.items()}
        out[f"{target}/h, {group}"] = {"mean": {str(L): v for L, v in m.items()}, "gain": m[2] - m[1],
                                       "sources": {str(L): v for L, v in tab.items()}}
        print(f"{target:2d}/h {group:13s} 1 s {m[1]:.3f}  2 s {m[2]:.3f}  gain {m[2] - m[1]:+.3f}   "
              + "  ".join(f"{s} {tab[1][s]:.2f}>{tab[2][s]:.2f}" for s in streams), flush=True)
    return out


def main(folds=range(5)):
    t = data.load("pool")[0]
    te = data.load("extra")[0]
    X, E = (np.load(w.OUT / f"{n}2.npy", mmap_mode="r") for n in ("pool", "extra"))
    fold = t.fold.to_numpy()
    for seed, k in itertools.product(SEEDS, folds):
        if (folder(k, seed) / "model.pt").exists():
            continue
        tr = np.flatnonzero((fold >= 0) & (fold != k))
        use = ~te.model.isin(extra.IN_SALFORD).to_numpy() if k == a.SALFORD else np.ones(len(te), bool)
        tag = "no_salford_models" if k == a.SALFORD else "all"
        fit(pd.concat([t.iloc[tr], te[use]], ignore_index=True), np.concatenate([X[tr], E[use]]),
            Halves([data.PROCESSED / "extra_runs" / f"{tag}_{k}_s{s}.pt" for s in SEEDS]), seed, folder(k, seed))
    out = compare(w.tau_audio(), w.drone_streams())
    out["pass"] = out["3/h, average of 3"]["gain"] >= MIN_GAIN
    (data.ROOT / "results" / "two_seconds_full.json").write_text(json.dumps(out, indent=2))
    print("pass:", out["pass"], flush=True)
    if out["pass"]:
        tr = np.flatnonzero(fold >= 0)
        for s in SEEDS:
            if not (data.ROOT / FINAL[s] / "model.pt").exists():
                fit(pd.concat([t.iloc[tr], te], ignore_index=True), np.concatenate([X[tr], np.asarray(E)]),
                    Halves([a.CACHE / f"final_teacher_s{q}.pt" for q in SEEDS]), s, data.ROOT / FINAL[s])


if __name__ == "__main__":
    main()
