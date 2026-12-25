"""A better small model: size, schedule and data chosen without the test drones.

1. Choose. Every candidate is trained, without a teacher, with two folds {a, b}
   left out. Its score on b counts only for test fold a, and the reverse.
2. Test. Each fold's choice is distilled from AST, exported to INT8 and scored
   once on the hidden sources (2 seeds). The same model without a teacher is
   scored too, to show what distillation adds.
3. Ship. A final model is trained on everything and written to
   models/drone_cnn_v2. It replaces the current one only if it passes the
   rule below, which was fixed before any result was seen.

Needs scripts/tune.py, ml_project.extra, ml_project.noise and both runs of
scripts/run_extra.py. Resumable. With the argument "early" it only trains the
candidates that do not need the noise recordings, then stops.
"""
import collections
import datetime as dt
import itertools
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from distill_and_export import TARGET_FA, onnx_scores  # noqa: E402
from run_ladder import per_source, source_weights  # noqa: E402

from ml_project import data, extra  # noqa: E402
from ml_project.augment import ALL  # noqa: E402
from ml_project.deploy import OnnxDetector, export  # noqa: E402
from ml_project.metrics import calibrate_threshold  # noqa: E402
from ml_project.models import ASTDetector, CNNDetector, YamnetDetector, predict, train  # noqa: E402

Spec = collections.namedtuple("Spec", "kind width epochs lr new noise")
CANDIDATES = {
    "w24": Spec("cnn", 24, 12, 2e-3, False, False), "w48": Spec("cnn", 48, 12, 2e-3, False, False),
    "w96": Spec("cnn", 96, 12, 2e-3, False, False), "w48 long": Spec("cnn", 48, 24, 2e-3, False, False),
    "w24 + new": Spec("cnn", 24, 12, 2e-3, True, False), "w96 + new": Spec("cnn", 96, 12, 2e-3, True, False),
    "yamnet": Spec("yamnet", 0, 6, 1e-3, False, False), "yamnet gentle": Spec("yamnet", 0, 6, 3e-4, False, False),
    "yamnet + new": Spec("yamnet", 0, 6, 1e-3, True, False),
    "yamnet gentle + new": Spec("yamnet", 0, 6, 3e-4, True, False),
    # Added after part 1 showed that YAMNet prefers a lower learning rate.
    "yamnet gentler + new": Spec("yamnet", 0, 6, 1e-4, True, False),
    "yamnet gentle long + new": Spec("yamnet", 0, 12, 3e-4, True, False),
    "w96 + new + noise": Spec("cnn", 96, 12, 2e-3, True, True),
    "yamnet gentle + new + noise": Spec("yamnet", 0, 6, 3e-4, True, True),
    "yamnet gentle long + new + noise": Spec("yamnet", 0, 12, 3e-4, True, True),
}
MIN_GAIN, MIN_SOURCES_UP, MAX_MS = 0.05, 7, 10.0
SEEDS = 2
CACHE = data.PROCESSED / "small"
SALFORD = 2


class Teachers(torch.nn.Module):
    """Average logit of several AST copies."""

    def __init__(self, paths):
        super().__init__()
        self.members = torch.nn.ModuleList()
        for p in paths:
            m = ASTDetector()
            m.load_state_dict(torch.load(p))
            self.members.append(m)

    def forward(self, x):
        return torch.stack([m(x).float() for m in self.members]).mean(0)


def main():
    CACHE.mkdir(exist_ok=True)
    t, audio = data.load("pool")
    te, ta = data.load("extra")
    audio, ta = np.asarray(audio), np.asarray(ta)
    early = sys.argv[1:] == ["early"]
    if not early:
        tn, na = data.load("noise")
    fold, y = t.fold.to_numpy(), t.label.to_numpy()
    cal, folds = np.flatnonzero(fold == -1), range(5)

    def training(out, spec):
        tr = np.flatnonzero((fold >= 0) & ~np.isin(fold, out))
        tt, xs = [t.iloc[tr]], [audio[tr]]
        if spec.new:
            # Keep Salford's drone models out whenever Salford is being tested.
            use = ~te.model.isin(extra.IN_SALFORD).to_numpy() if SALFORD in out else np.ones(len(te), bool)
            tt.append(te[use])
            xs.append(ta[use])
        if spec.noise:
            tt.append(tn)
            xs.append(np.asarray(na))
        return pd.concat(tt, ignore_index=True), np.concatenate(xs)

    def fit(c, out, seed, teacher=None):
        q = CANDIDATES[c]
        tt, x = training(out, q)
        net = YamnetDetector() if q.kind == "yamnet" else CNNDetector(q.width)
        return train(net, x, tt.label.to_numpy(), ALL, epochs=q.epochs, lr=q.lr, seed=seed,
                     weights=source_weights(tt), teacher=teacher), tt, x

    def full(idx, s):
        v = np.full(len(t), np.nan)
        v[idx] = s
        return v

    # 1. choose
    val = {c: {a: [] for a in folds} for c in CANDIDATES}
    for c, q in CANDIDATES.items():
        if early and q.noise:
            continue
        for a, b in itertools.combinations(folds, 2):
            path = CACHE / f"{c.replace(' ', '_')}_{a}-{b}.npy"
            if not path.exists():
                idx = np.r_[np.flatnonzero(np.isin(fold, (a, b))), cal]
                np.save(path, full(idx, predict(fit(c, (a, b), 0)[0], audio[idx])))
            s = np.load(path)
            for test, held in ((a, b), (b, a)):
                val[c][test] += [r["pd1"] for r in per_source(t, s, np.flatnonzero(fold == held), cal).values()]
        print(f"{c:28s} mean {np.mean([np.mean(v) for v in val[c].values()]):.3f}  validation Pd1 by test fold: " + " ".join(f"{np.mean(val[c][k]):.3f}" for k in folds), flush=True)
    if early:
        return
    pick = {k: max(CANDIDATES, key=lambda c: np.mean(val[c][k])) for k in folds}
    print("chosen without looking at the test fold:", pick, flush=True)

    # 2. test
    def quant(tt, x, seed=0):
        rng, lab = np.random.default_rng(seed), tt.label.to_numpy()
        return x[np.r_[rng.choice(np.flatnonzero(lab == 1), 100), rng.choice(np.flatnonzero(lab == 0), 100)]]

    def teachers(k, spec):
        if not (spec.new or spec.noise):
            return Teachers([data.PROCESSED / f"teacher_fold{k}.pt"])
        tag = "no_salford_models" if k == SALFORD else "all"
        runs = data.PROCESSED / ("noise_runs" if spec.noise else "extra_runs")
        return Teachers([runs / f"{tag}_{k}_s{s}.pt" for s in range(3)])

    res = {n: collections.defaultdict(list) for n in ("no teacher", "distilled", "distilled INT8")}
    for k in folds:
        idx = np.r_[np.flatnonzero(fold == k), cal]
        teacher = None
        for seed in range(SEEDS):
            path = CACHE / f"test_{k}_s{seed}.npz"
            if not path.exists():
                teacher = teacher or teachers(k, CANDIDATES[pick[k]])
                plain = fit(pick[k], (k,), seed)[0]
                s, tt, x = fit(pick[k], (k,), seed, teacher)
                got = {"no teacher": predict(plain, audio[idx]), "distilled": predict(s, audio[idx])}
                folder = data.PROCESSED / (f"export_v2_fold{k}" + (f"_s{seed}" if seed else ""))
                export(s, folder, quant(tt, x))      # moves the model to the CPU
                np.savez(path, **got, **{
                                  "distilled INT8": onnx_scores(folder, "model_int8.onnx", audio[idx])})
            for n, v in np.load(path).items():
                for src, r in per_source(t, full(idx, v), np.flatnonzero(fold == k), cal).items():
                    res[n][src].append(r)
        print(f"fold {k} ({pick[k]}) INT8 Pd1:",
              {s: round(np.mean([r['pd1'] for r in v]), 2) for s, v in res["distilled INT8"].items()
               if s in set(t.source[(fold == k) & (y == 1)])}, flush=True)
    out = {"validation": {c: {str(k): float(np.mean(v)) for k, v in d.items()} for c, d in val.items()},
           "chosen": {str(k): v for k, v in pick.items()}, "models": {}}
    for n, d in res.items():
        src = {s: {m: float(np.mean([r[m] for r in rs])) for m in rs[0]} for s, rs in d.items()}
        summ = {m: float(np.mean([v[m] for v in src.values()])) for m in src["dad"]}
        out["models"][n] = {"summary": summ, "sources": src}
        print(f"{n:15s} AUC {summ['auc']:.3f} Pd1 {summ['pd1']:.3f} Pd5 {summ['pd5']:.3f} "
              f"frozen Pd {summ['cal_pd1%']:.3f} FPR {summ['cal_fpr1%']:.3f}", flush=True)

    # 3. ship: the most often chosen candidate, ties by overall validation score
    votes = collections.Counter(pick.values())
    c = max(votes, key=lambda q: (votes[q], np.mean([np.mean(val[q][k]) for k in folds])))
    tt, x = training((), CANDIDATES[c])
    paths = [CACHE / f"final_teacher_s{s}.pt" for s in range(3)]
    for seed, p in enumerate(paths):
        if not p.exists():
            m = train(ASTDetector(), x, tt.label.to_numpy(), ALL, epochs=3, lr=3e-5, batch=32, seed=seed,
                      weights=source_weights(tt))
            torch.save(m.state_dict(), p)
    final = fit(c, (), 0, Teachers(paths))[0]
    folder = data.ROOT / "models" / "drone_cnn_v2"
    export(final, folder, quant(tt, x))
    torch.save(final.state_dict(), folder / "model.pt")
    d = OnnxDetector(folder, "model_int8.onnx")
    ms = sum(d.timing())
    cfg = json.loads((data.ROOT / "config" / "detector.json").read_text())
    cfg |= {"model_dir": "models/drone_cnn_v2", "model": "model_int8.onnx", "target_fa": TARGET_FA,
            "threshold_logit": calibrate_threshold(onnx_scores(folder, "model_int8.onnx", audio[cal]), TARGET_FA),
            "calibrated_on": f"{len(cal)} reserved background clips, {dt.date.today()}"}
    (data.ROOT / "config" / "detector_v2.json").write_text(json.dumps(cfg, indent=2) + "\n")

    old = json.loads((data.ROOT / "results" / "deployment.json").read_text())["Student, ONNX INT8"]["sources"]
    new = out["models"]["distilled INT8"]["sources"]
    gain = float(np.mean([new[s]["pd1"] - old[s]["pd1"] for s in old]))
    up = sum(new[s]["pd1"] > old[s]["pd1"] for s in old)
    better = gain >= MIN_GAIN and up >= MIN_SOURCES_UP and ms <= MAX_MS
    out["final"] = {"candidate": c, "kb": (folder / "model_int8.onnx").stat().st_size / 1024, "ms": ms,
                    "gain": gain, "sources_up": up, "clearly_better": bool(better)}
    print(out["final"], flush=True)
    if better:
        live = data.ROOT / "config" / "detector.json"
        if not (backup := live.with_name("detector_v1.json")).exists():
            shutil.copy(live, backup)          # models/drone_cnn itself is left untouched
        shutil.copy(live.with_name("detector_v2.json"), live)
    (data.ROOT / "results" / "small_model.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
