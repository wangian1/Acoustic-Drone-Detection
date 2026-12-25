"""Do more kinds of drones help? Same hidden sources, before and after.

1. Reverse test: the existing AST models (never trained on the new recordings)
   on the new drones and on background from the DJI Flip microphones.
2. Retrain each fold with the new recordings added to training, using the
   settings scripts/tune.py chose for that fold, then score the same hidden
   sources. A second Salford run leaves out the drone models Salford also has.

With the argument "noise", the FSD50K and TAU background sounds are added too
(results/noise_data.json), and only the version without shared models is run.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from run_ladder import per_source, source_weights  # noqa: E402
from tune import CANDIDATES  # noqa: E402

from ml_project import data, extra  # noqa: E402
from ml_project.augment import ALL  # noqa: E402
from ml_project.metrics import calibrate_threshold  # noqa: E402
from ml_project.models import DEVICE, ASTDetector, predict, train  # noqa: E402

NOISE = sys.argv[1:] == ["noise"]
CACHE = data.PROCESSED / ("noise_runs" if NOISE else "extra_runs")
SEEDS = 3


def reverse_test(audio, cal, te, ta):
    hit = []
    for k in range(5):
        m = ASTDetector()
        m.load_state_dict(torch.load(data.PROCESSED / f"teacher_fold{k}.pt"))
        m.to(DEVICE)
        hit.append(predict(m, ta) >= calibrate_threshold(predict(m, audio[cal]), 0.01))
    te = te.assign(hit=np.mean(hit, 0))
    out = {"by_model": te[te.label == 1].groupby("model").hit.mean().to_dict(),
           "flip_by_distance": te[te.model == "flip"].groupby("distance").hit.mean().to_dict(),
           "background": te[te.label == 0].groupby("category").hit.mean().to_dict()}
    print(json.dumps(out, indent=1), flush=True)
    return {a: {str(k): float(v) for k, v in d.items()} for a, d in out.items()}


def main():
    CACHE.mkdir(exist_ok=True)
    t, audio = data.load("pool")
    te, ta = data.load("extra")
    if NOISE:
        tn, na = data.load("noise")
        te, ta = pd.concat([te, tn], ignore_index=True), np.concatenate([ta, na])
    audio, ta = np.asarray(audio), np.asarray(ta)
    fold, cal = t.fold.to_numpy(), np.flatnonzero(t.fold == -1)
    tune = json.loads((data.ROOT / "results" / "tuning.json").read_text())
    out = {} if NOISE else {"reverse_test": reverse_test(audio, cal, te, ta)}

    def run(tag, k, seed, use):
        path = CACHE / f"{tag}_{k}_s{seed}.npy"
        if path.exists():
            return np.load(path)
        tr = np.flatnonzero((fold >= 0) & (fold != k))
        tt = pd.concat([t.iloc[tr], te[use]], ignore_index=True)
        m = train(ASTDetector(), np.concatenate([audio[tr], ta[use]]), tt.label.to_numpy(), ALL, batch=32,
                  seed=seed, weights=source_weights(tt), **CANDIDATES[tune["chosen"][str(k)]])
        idx = np.r_[np.flatnonzero(fold == k), cal]
        s = np.full(len(t), np.nan)
        s[idx] = predict(m, audio[idx])
        np.save(path, s)
        torch.save(m.state_dict(), CACHE / f"{tag}_{k}_s{seed}.pt")
        return s

    every = np.ones(len(te), bool)
    unseen = ~te.model.isin(extra.IN_SALFORD).to_numpy()
    single, average = {}, {}
    for k in range(5):
        # Salford's fold: leave out the models Salford also contains.
        runs = [("all", every)] + ([("no_salford_models", unseen)] if k == 2 else [])
        for tag, use in runs[-1:] if NOISE else runs:
            ss = [run(tag, k, seed, use) for seed in range(SEEDS)]
            test = np.flatnonzero(fold == k)
            one = [per_source(t, s, test, cal) for s in ss]
            avg = per_source(t, np.mean(ss, 0), test, cal)
            for src in avg:
                name = src if tag == "all" or NOISE else f"{src} ({tag})"
                single[name] = {m: float(np.mean([r[src][m] for r in one])) for m in avg[src]}
                average[name] = avg[src]
                print(f"fold {k} {name:32s} single Pd1 {single[name]['pd1']:.3f}  average Pd1 {avg[src]['pd1']:.3f}", flush=True)
    for label, before, after in (("single model", "AST, tuned", single),
                                 ("3-model average", "AST, tuned, 3-model average", average)):
        b = tune[before]["sources"]
        strict = {s: after.get(f"{s} (no_salford_models)", after[s]) for s in b}
        for m in ("auc", "pd1", "pd5"):
            f = lambda d: np.mean([d[s][m] for s in b])  # noqa: E731
            print(f"{label:16s} {m}: before {f(b):.3f}  after {f(after):.3f}  after, no shared models {f(strict):.3f}", flush=True)
        out[label] = {"before": b, "after": after, "after_no_shared_models": strict}
    (data.ROOT / "results" / ("noise_data.json" if NOISE else "extra_data.json")).write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
