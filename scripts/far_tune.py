"""Gentler distance training: pick a setting without Salford, then test once.

scripts/far_test.py failed: 40% distant clips with noise up to 10 dB louder
than the drone cost 14 points on normal clips. Here noise is never louder than
the clip. Everything below was fixed before running.

Choice. Three settings, seeds 0 and 1, folds 0, 1, 3 and 4 (Salford is hidden
in fold 2 and is not scored). Against the live recipe's same folds and seeds a
setting must lose at most 0.03 of mean Pd at 1% FA, not flag more traffic, and
gain at least 0.03 on simulated distance (mean of +5, 0 and -5 dB). The largest
simulated gain wins. If none qualifies, stop: Salford stays unused.

Test. The winner gets its missing models, and the average of 3 seeds is
compared with the live recipe's average of 3 on all five folds: Salford at
50-100 m up by at least 0.10, traffic not up, mean Pd at 1% FA down at most 0.03.

    far_tune.py train SETTING FOLD SEED | choose | final
    scripts/far_tune.sh        # everything in order; resumable
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402
import far_test as f  # noqa: E402

from ml_project import data, extra  # noqa: E402
from ml_project.augment import ALL, far_away  # noqa: E402
from ml_project.deploy import export  # noqa: E402
from ml_project.metrics import calibrate_threshold  # noqa: E402
from ml_project.models import YamnetDetector, train  # noqa: E402
from ml_project.noise import HARD  # noqa: E402

# name -> (share of clips made distant, clip level above the noise in dB, add FSD50K engines and wind)
SETTINGS = {"few": (0.15, (0, 15), True), "few_own_noise": (0.15, (0, 15), False), "more": (0.30, (0, 15), True)}
CHOICE_FOLDS, CHOICE_SEEDS, SIM = (0, 1, 3, 4), (0, 1), (5, 0, -5)
LIVE, OUT = "live", data.PROCESSED / "far_tune"
RESULT = data.ROOT / "results" / "far_tune.json"


def folder(name, k, s):
    return a.folder(k, s) if name == LIVE else data.PROCESSED / f"export_far_{name}_fold{k}_s{s}"


def fit(name, k, s):
    out = folder(name, k, s)
    if (out / "model.pt").exists():
        return
    share, snr, more_noise = SETTINGS[name]
    t, audio = data.load("pool")
    te, ta = data.load("extra")
    audio, ta, fold = np.asarray(audio), np.asarray(ta), t.fold.to_numpy()
    tr = np.flatnonzero((fold >= 0) & (fold != k))
    use = ~te.model.isin(extra.IN_SALFORD).to_numpy() if k == a.SALFORD else np.ones(len(te), bool)
    tt, x = pd.concat([t.iloc[tr], te[use]], ignore_index=True), np.concatenate([audio[tr], ta[use]])
    y = tt.label.to_numpy()
    bank = x[y == 0]
    if more_noise:
        tn, tna = data.load("noise")
        bank = np.concatenate([bank, np.asarray(tna)[((tn.source == "fsd50k") & tn.category.isin(HARD)).to_numpy()]])
    bank = torch.as_tensor(bank).cuda()
    tag = "no_salford_models" if k == a.SALFORD else "all"
    teacher = a.Teachers([data.PROCESSED / "extra_runs" / f"{tag}_{k}_s{q}.pt" for q in range(3)])
    m = train(YamnetDetector(), x, y, ALL, epochs=a.PICK.epochs, lr=a.PICK.lr, seed=s, weights=a.source_weights(tt),
              teacher=teacher, far=lambda c: far_away(c, bank, p=share, snr_db=snr))
    rng = np.random.default_rng(0)
    export(m, out, x[np.r_[rng.choice(np.flatnonzero(y == 1), 100), rng.choice(np.flatnonzero(y == 0), 100)]])
    torch.save(m.state_dict(), out / "model.pt")              # written last: marks the model as finished
    print("trained", out.name, flush=True)


class Scorer:
    def __init__(self):
        OUT.mkdir(exist_ok=True)
        self.t, audio = data.load("pool")
        self.audio, self.fold = np.asarray(audio), self.t.fold.to_numpy()
        self.cal = np.flatnonzero(self.fold == -1)
        self.files = np.array(sorted((data.RAW / "idmt_traffic" / "IDMT_Traffic" / "audio").glob("*.wav")))
        self.sims = {}

    def raw(self, name, k, s):
        """Logits of one model on everything except the flyovers, cached."""
        path = OUT / f"{name}_{k}_s{s}.npz"
        if not path.exists():
            w = folder(name, k, s)
            if k not in self.sims:
                self.sims[k] = f.simulated(self.t, self.audio, k)
            z = {"pool": f.parallel(f.score_clips, w, self.audio[np.r_[np.flatnonzero(self.fold == k), self.cal]]),
                 "traffic": f.parallel(f.score_files, w, self.files),
                 **{f"sim{q}": f.parallel(f.score_clips, w, self.sims[k][1][q]) for q in SIM}}
            np.savez(path, **z)
            print("scored", path.stem, flush=True)
        return dict(np.load(path))

    def measure(self, name, k, seeds):
        """Metrics of the average of `seeds` on fold k, and its threshold."""
        z = [self.raw(name, k, s) for s in seeds]
        z = {q: np.mean([v[q] for v in z], 0) for q in z[0]}
        test = np.flatnonzero(self.fold == k)
        full = np.full(len(self.t), np.nan)
        full[np.r_[test, self.cal]] = z["pool"]
        thr = calibrate_threshold(full[self.cal], 0.01)
        src = self.t.source.to_numpy()[test][self.t.label.to_numpy()[test] == 1]
        return {"pd1": {s: v["pd1"] for s, v in a.per_source(self.t, full, test, self.cal).items()},
                "sim": {s: float(np.mean([(z[f"sim{q}"] >= thr)[src == s].mean() for q in SIM])) for s in np.unique(src)},
                "traffic": float((z["traffic"] >= thr).mean()), "thr": thr, "thr_traffic": calibrate_threshold(z["traffic"], 0.01)}


def summary(ms):
    """Mean over sources (or folds for traffic); `ms` is a list of measure() results."""
    mean = lambda q: float(np.mean([v for m in ms for v in m[q].values()]))  # noqa: E731
    return {"pd1": mean("pd1"), "sim": mean("sim"), "traffic": float(np.mean([m["traffic"] for m in ms]))}


def save(key, value):
    r = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    r[key] = value
    RESULT.write_text(json.dumps(r, indent=2, default=float))


def choose():
    sc = Scorer()
    tab = {n: summary([sc.measure(n, k, [s]) for k in CHOICE_FOLDS for s in CHOICE_SEEDS]) for n in (LIVE, *SETTINGS)}
    live, ok = tab[LIVE], {}
    for n, v in tab.items():
        if n != LIVE:
            ok[n] = v["pd1"] >= live["pd1"] - 0.03 and v["traffic"] <= live["traffic"] and v["sim"] >= live["sim"] + 0.03
        print(f"{n:14s} normal {v['pd1']:.3f}  traffic {v['traffic']:.4f}  simulated distance {v['sim']:.3f}  {'' if n == LIVE else 'qualifies' if ok[n] else 'no'}")
    good = [n for n in ok if ok[n]]
    winner = max(good, key=lambda n: tab[n]["sim"]) if good else None
    save("choice", {"table": tab, "qualifies": ok, "winner": winner})
    (OUT / "winner.txt").write_text(winner or "none")
    print("winner:", winner, flush=True)


def final(name=None):
    name = name or (OUT / "winner.txt").read_text().strip()
    sc, seeds = Scorer(), (0, 1, 2)
    ms = {n: {k: sc.measure(n, k, seeds) for k in a.FOLDS} for n in (LIVE, name)}
    tab = {n: summary(list(v.values())) for n, v in ms.items()}
    clips, dist, flight = f.flyovers()
    z = {n: np.mean([f.parallel(f.score_clips, folder(n, a.SALFORD, s), clips) for s in seeds], 0) for n in ms}
    mid, res = (dist >= 50) & (dist < 100), {"setting": name, "summary": tab, "folds": ms, "salford": {}}
    for rule, key in (("1% on reserved clips", "thr"), ("1% on traffic", "thr_traffic")):
        o, n = (z[q] >= ms[q][a.SALFORD][key] for q in (LIVE, name))
        rows = {f"{lo}-{hi} m": [float(o[m].mean()), float(n[m].mean())]
                for lo, hi in zip(f.BINS, f.BINS[1:]) if (m := (dist >= lo) & (dist < hi)).any()}
        ci = f.gain_interval(n[mid], o[mid], flight[mid])
        res["salford"][rule] = {"bins": rows, "50-100 m": [float(o[mid].mean()), float(n[mid].mean())], "gain_95": ci}
        print(f"Salford, threshold {rule}, live > {name}:  " + "  ".join(f"{b} {p:.2f}>{q:.2f}" for b, (p, q) in rows.items()))
        print(f"  50-100 m {o[mid].mean():.3f} > {n[mid].mean():.3f}, change 95% [{ci[0]:+.2f}, {ci[1]:+.2f}]")
    old, new, s = tab[LIVE], tab[name], res["salford"]["1% on reserved clips"]["50-100 m"]
    for q in old:
        print(f"{q:8s} {old[q]:.4f} > {new[q]:.4f}")
    res["checks"] = {"range": s[1] - s[0] >= 0.10, "traffic": new["traffic"] <= old["traffic"], "near": new["pd1"] >= old["pd1"] - 0.03}
    res["pass"] = all(res["checks"].values())
    save("final", res)
    print("checks:", res["checks"], " pass:", res["pass"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        fit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        {"choose": choose, "final": final}[sys.argv[1]]()
