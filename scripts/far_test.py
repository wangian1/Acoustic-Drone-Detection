"""Does training on simulated distant drones help at long range?

Five models, one per fold, seed 0: the live recipe plus `augment.far_away`.
Compared with the live recipe's own seed 0 fold models. One setting only,
nothing is tuned, so Salford's real flyovers stay an honest test.

Fixed beforehand. Thresholds: 1% on the reserved background clips. Pass if
  1. Salford detection at 50-100 m rises by at least 0.10,
  2. IDMT-Traffic windows wrongly flagged (mean of 5 folds) do not rise,
  3. mean Pd at 1% FA on the ten hidden sources falls by at most 0.03.
Also reported: Salford at equal traffic false alarms, and simulated distance
on every hidden source with noise from its own hidden backgrounds.

Far noise is the fold's training backgrounds plus FSD50K's engines, wind and
similar. TAU Mobile and IDMT-Traffic are not used: they serve as tests.

    far_test.py train     # GPU; resumable
    far_test.py score     # separate process, so training memory is released
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402
from range_curve import BINS, HEIGHT, SPEED  # noqa: E402

from ml_project import data, extra, pool  # noqa: E402
from ml_project.augment import ALL, distant, far_away  # noqa: E402
from ml_project.deploy import OnnxDetector, export  # noqa: E402
from ml_project.metrics import calibrate_threshold  # noqa: E402
from ml_project.models import YamnetDetector, train  # noqa: E402
from ml_project.noise import HARD  # noqa: E402

SR, SEED = data.SR, 0
SNRS = (10, 5, 0, -5, -10)
SIM_METRES = 100


def folder(name, k):
    return a.folder(k, SEED) if name == "live recipe" else data.PROCESSED / f"export_far_fold{k}"


def train_all():
    t, audio = data.load("pool")
    te, ta = data.load("extra")
    tn, tna = data.load("noise")
    audio, ta, fold = np.asarray(audio), np.asarray(ta), t.fold.to_numpy()
    hard = np.asarray(tna)[((tn.source == "fsd50k") & tn.category.isin(HARD)).to_numpy()]
    # Fold 2 hides Salford, the test that matters most, so it goes first.
    for k in sorted(a.FOLDS, key=lambda k: k != a.SALFORD):
        out = folder("far", k)
        if (out / "model.pt").exists():
            continue
        tr = np.flatnonzero((fold >= 0) & (fold != k))
        use = ~te.model.isin(extra.IN_SALFORD).to_numpy() if k == a.SALFORD else np.ones(len(te), bool)
        tt, x = pd.concat([t.iloc[tr], te[use]], ignore_index=True), np.concatenate([audio[tr], ta[use]])
        y = tt.label.to_numpy()
        tag = "no_salford_models" if k == a.SALFORD else "all"
        teacher = a.Teachers([data.PROCESSED / "extra_runs" / f"{tag}_{k}_s{s}.pt" for s in range(3)])
        bank = torch.as_tensor(np.concatenate([x[y == 0], hard])).cuda()
        m = train(YamnetDetector(), x, y, ALL, epochs=a.PICK.epochs, lr=a.PICK.lr, seed=SEED,
                  weights=a.source_weights(tt), teacher=teacher, far=lambda c, b=bank: far_away(c, b),
                  log=lambda s: print(s, flush=True))
        rng = np.random.default_rng(0)
        export(m, out, x[np.r_[rng.choice(np.flatnonzero(y == 1), 100), rng.choice(np.flatnonzero(y == 0), 100)]])
        torch.save(m.state_dict(), out / "model.pt")          # written last: marks the model as finished
        print("trained", out.name, flush=True)
        del m, teacher, bank
        torch.cuda.empty_cache()


def score_clips(where, clips):
    d = OnnxDetector(where)
    return np.array([d.logit(c / 32768) for c in clips], np.float32)


def score_files(where, paths):
    d, out = OnnxDetector(where), []
    for p in paths:
        x = pool.first_channel(p)
        out += [d.logit(x[i:i + SR]) for i in range(0, len(x) - SR + 1, SR)]
    return np.array(out, np.float32)


def parallel(f, where, items):
    return np.concatenate(Parallel(data.WORKERS)(delayed(f)(where, items[i]) for i in np.array_split(np.arange(len(items)), 24)))


def flyovers():
    """(clips, distance, flight) as in range_curve.py: half-overlapping seconds."""
    clips, dist, flight = [], [], []
    for j, p in enumerate(sorted((data.RAW / "salford").glob("Ed_*_F15_*_M5.wav"))):
        x = data.load_audio(p)
        c = pool.closest_second(x)
        for i in range(0, len(x) - SR + 1, SR // 2):
            clips.append(np.clip(np.round(x[i:i + SR] * 32767), -32768, 32767).astype(np.int16))
            dist.append(np.hypot(HEIGHT, SPEED * (i / SR + 0.5 - c)))
            flight.append(j)
    return np.stack(clips), np.array(dist), np.array(flight)


def simulated(t, audio, k):
    """{snr: clips} of the fold's hidden drones at 100 m, in its hidden noise."""
    rng, fold, y = np.random.default_rng(0), t.fold.to_numpy(), t.label.to_numpy()
    i = np.flatnonzero((fold == k) & (y == 1))
    n = audio[rng.choice(np.flatnonzero((fold == k) & (y == 0) & t.source.isin(["tut", "esc50"]).to_numpy()), len(i))]
    f = lambda v: torch.from_numpy(v.astype(np.float32) / 32768)  # noqa: E731
    c = lambda v: torch.full((len(i), 1), float(v))  # noqa: E731
    out = {s: distant(f(audio[i]), c(SIM_METRES), c(20), c(0.6), f(n), c(s)).numpy() for s in SNRS}
    return i, {s: np.round(v * 32767).astype(np.int16) for s, v in out.items()}


def gain_interval(new, old, flight, n=5000):
    """95% interval of the change, resampling whole flights."""
    rng, ids, g = np.random.default_rng(0), np.unique(flight), []
    d = new.astype(float) - old
    for _ in range(n):
        g.append(np.concatenate([d[flight == f] for f in rng.choice(ids, len(ids))]).mean())
    return [float(v) for v in np.percentile(g, [2.5, 97.5])]


def score_all():
    t, audio = data.load("pool")
    audio, fold, y = np.asarray(audio), t.fold.to_numpy(), t.label.to_numpy()
    cal = np.flatnonzero(fold == -1)
    files = np.array(sorted((data.RAW / "idmt_traffic" / "IDMT_Traffic" / "audio").glob("*.wav")))
    fly, dist, flight = flyovers()
    sims = {k: simulated(t, audio, k) for k in a.FOLDS}
    out, hits = {}, {}
    for name in ("live recipe", "far"):
        r = {"sources": {}, "traffic": {}, "simulated": {str(s): {} for s in SNRS}}
        for k in a.FOLDS:
            w, test = folder(name, k), np.flatnonzero(fold == k)
            z = np.full(len(t), np.nan)
            z[np.r_[test, cal]] = parallel(score_clips, w, audio[np.r_[test, cal]])
            thr = calibrate_threshold(z[cal], 0.01)
            r["sources"] |= a.per_source(t, z, test, cal)
            traffic = parallel(score_files, w, files)
            r["traffic"][k] = float((traffic >= thr).mean())
            i, clips = sims[k]
            for s in SNRS:
                q = parallel(score_clips, w, clips[s]) >= thr
                for src in t.source.iloc[i].unique():
                    r["simulated"][str(s)][src] = float(q[(t.source.iloc[i] == src).to_numpy()].mean())
            if k == a.SALFORD:
                q = parallel(score_clips, w, fly)
                hits[name] = {"1% on reserved clips": q >= thr, "1% on traffic": q >= calibrate_threshold(traffic, 0.01)}
            print(name, "fold", k, "scored", flush=True)
        r["pd1"] = float(np.mean([v["pd1"] for v in r["sources"].values()]))
        r["traffic_mean"] = float(np.mean(list(r["traffic"].values())))
        r["simulated_mean"] = {s: float(np.mean(list(v.values()))) for s, v in r["simulated"].items()}
        out[name] = r
    old, new = out["live recipe"], out["far"]
    out["salford"], mid = {}, (dist >= 50) & (dist < 100)
    for rule in hits["far"]:
        o, n = hits["live recipe"][rule], hits["far"][rule]
        rows = {f"{lo}-{hi} m": [float(o[m].mean()), float(n[m].mean())]
                for lo, hi in zip(BINS, BINS[1:]) if (m := (dist >= lo) & (dist < hi)).any()}
        out["salford"][rule] = {"bins": rows, "50-100 m": [float(o[mid].mean()), float(n[mid].mean())],
                                "gain_95": gain_interval(n[mid], o[mid], flight[mid])}
        print(f"\nSalford flyovers, threshold {rule}: live recipe > far")
        print("  " + "  ".join(f"{b} {p:.2f}>{q:.2f}" for b, (p, q) in rows.items()))
        s = out["salford"][rule]
        print(f"  50-100 m {s['50-100 m'][0]:.3f} > {s['50-100 m'][1]:.3f}, change 95% [{s['gain_95'][0]:+.2f}, {s['gain_95'][1]:+.2f}]")
    print(f"\ntraffic flagged {old['traffic_mean']:.4f} > {new['traffic_mean']:.4f}   Pd at 1% FA, hidden sources {old['pd1']:.3f} > {new['pd1']:.3f}")
    print("  " + "  ".join(f"{s} {old['sources'][s]['pd1']:.2f}>{new['sources'][s]['pd1']:.2f}" for s in old["sources"]))
    print("simulated 100 m, by dB above noise: " + "  ".join(f"{s} {old['simulated_mean'][s]:.2f}>{new['simulated_mean'][s]:.2f}" for s in old["simulated_mean"]))
    s = out["salford"]["1% on reserved clips"]["50-100 m"]
    out["checks"] = {"range": s[1] - s[0] >= 0.10, "traffic": new["traffic_mean"] <= old["traffic_mean"],
                     "near": new["pd1"] >= old["pd1"] - 0.03}
    out["pass"] = all(out["checks"].values())
    print("checks:", out["checks"], " pass:", out["pass"], flush=True)
    (data.ROOT / "results" / "far_test.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    {"train": train_all, "score": score_all}[sys.argv[1]]()
