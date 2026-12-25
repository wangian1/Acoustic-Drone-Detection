"""Nested cross-validation: improve AST without tuning on the test drones.

Stage 1 trains every candidate with two folds left out, {a, b}. Its score on b
counts only towards the choice made for test fold a, and the other way round,
so no test drone ever influences the settings used to test it.
Stage 2 retrains each fold's winner on its four folds, with three seeds, and
scores the hidden fold once. Finished pieces are cached, so it can resume.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from run_ladder import per_source, source_weights  # noqa: E402

from ml_project import data  # noqa: E402
from ml_project.augment import ALL  # noqa: E402
from ml_project.models import ASTDetector, predict, train  # noqa: E402

HARD = dict(snr_db=(0, 20), p_noise=0.6)
CANDIDATES = {
    "base": dict(epochs=3, lr=3e-5),
    "longer": dict(epochs=6, lr=3e-5),
    "gentle": dict(epochs=5, lr=1e-5),
    "noisy": dict(epochs=3, lr=3e-5, aug=HARD),
    "noisy, longer": dict(epochs=6, lr=3e-5, aug=HARD),
}
CACHE = data.PROCESSED / "tune"


def main():
    CACHE.mkdir(exist_ok=True)
    t, audio = data.load("pool")
    audio, y, fold = np.asarray(audio), t.label.to_numpy(), t.fold.to_numpy()
    cal, folds = np.flatnonzero(fold == -1), range(5)

    def run(tag, cfg, out_folds, seed):
        path = CACHE / (tag.replace(" ", "_").replace(",", "") + f"_{'-'.join(map(str, out_folds))}_s{seed}.npy")
        if path.exists():
            return np.load(path)
        tr = np.flatnonzero((fold >= 0) & ~np.isin(fold, out_folds))
        idx = np.r_[np.flatnonzero(np.isin(fold, out_folds)), cal]
        m = train(ASTDetector(), audio[tr], y[tr], ALL, batch=32, seed=seed,
                  weights=source_weights(t.iloc[tr]), **cfg)
        s = np.full(len(t), np.nan)
        s[idx] = predict(m, audio[idx])
        np.save(path, s)
        return s

    val = {c: {a: [] for a in folds} for c in CANDIDATES}
    for c, cfg in CANDIDATES.items():
        for a, b in itertools.combinations(folds, 2):
            s = run(c, cfg, (a, b), 0)
            for test, held in ((a, b), (b, a)):
                val[c][test] += [r["pd1"] for r in per_source(t, s, np.flatnonzero(fold == held), cal).values()]
        print(f"{c:14s} validation Pd1 by test fold: "
              + " ".join(f"{np.mean(val[c][k]):.3f}" for k in folds), flush=True)
    pick = {k: max(CANDIDATES, key=lambda c: np.mean(val[c][k])) for k in folds}
    print("chosen without looking at the test fold:", pick, flush=True)

    one, three = {}, {}
    for k in folds:
        te = np.flatnonzero(fold == k)
        s = [run(pick[k], CANDIDATES[pick[k]], (k,), seed) for seed in range(3)]
        for q in s:
            for src, r in per_source(t, q, te, cal).items():
                one.setdefault(src, []).append(r)
        three.update(per_source(t, np.mean(s, 0), te, cal))
    one = {src: {m: float(np.mean([r[m] for r in rs])) for m in rs[0]} for src, rs in one.items()}
    out = {"validation": {c: {str(k): float(np.mean(v)) for k, v in d.items()} for c, d in val.items()},
           "chosen": {str(k): v for k, v in pick.items()}}
    for name, r in (("AST, tuned", one), ("AST, tuned, 3-model average", three)):
        summ = {m: [float(f([v[m] for v in r.values()])) for f in (np.mean, np.min, np.max)] for m in r["dad"]}
        out[name] = {"summary": summ, "sources": r}
        print(f"{name:28s} AUC {summ['auc'][0]:.3f} Pd1 {summ['pd1'][0]:.3f} Pd5 {summ['pd5'][0]:.3f} "
              f"frozen Pd {summ['cal_pd1%'][0]:.3f} FPR {summ['cal_fpr1%'][0]:.3f}", flush=True)
        print("   ", {src: round(v["pd1"], 2) for src, v in r.items()}, flush=True)
    (data.ROOT / "results" / "tuning.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
