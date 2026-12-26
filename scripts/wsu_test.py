"""Does training on the Western Sydney March flights help at 25-75 m?

The live two-second recipe, trained again on every fold with a DJI Air 3 added:
flights mar1 and mar2 up to 75 m (further out it is no louder than the field),
and drone-free sound of the same microphones and days: before take-off, and the
first half of mar2's tail. Drone and drone-free clips get equal total weight,
so neither the wind nor the microphone says "drone". Both learn from their
label only, because the teacher has never heard faint drones. Two of the six
microphones are used. One fixed gain (40 dB) lifts the quiet recordings.

Tests, unheard by every model: flights nov (another day) and oct (another
place), the second half of the tail, DDL, traffic, and each fold's own hidden
drones. Alert rule "2 or 30", thresholds set anew for each version on TAU at the
live setting's budget (0.127% of time, at most 3 alerts per hour).

Passes if ALL hold, fixed before training (averages of 3 copies, mean of folds):
  range    time in alert at 25-75 m, mean of nov and oct, up by at least 0.10
  field    false time on held-out field sound up by at most 0.005
  city     false time on traffic up by at most 0.001, and on Flip field not up
  near     hidden drones, and DDL at 0-50 m, each down by at most 0.03
  falls    nov and oct: from 25 m on, no distance band more than 0.05 above the
           nearer one (0-25 m is left out: in nov even the live recipe scores
           lower there than at 25-50 m; changed before any new model was scored);
           Salford flyovers: beyond 100 m not more than 0.10 above the live recipe

    wsu_test.py train FOLD SEED | final      (scripts/wsu_test.sh runs it all)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402
import two_seconds as w  # noqa: E402
import two_seconds_full as full  # noqa: E402

from ml_project import data, extra, wsu  # noqa: E402
from ml_project.augment import ALL  # noqa: E402
from ml_project.deploy import OnnxDetector, export  # noqa: E402
from ml_project.models import YamnetDetector, train  # noqa: E402

SR, SEEDS, GAIN, FAR, MICS = data.SR, (0, 1, 2), 100.0, 75, (0, 5)
HALF = 1577                      # mar2's tail: training before this second, test after
CACHE = data.PROCESSED / "wsu_test"
BANDS = [(0, 25), (25, 50), (50, 75), (75, 100), (100, 150), (150, 200)]


def folder(k, s):
    return data.PROCESSED / f"export_wsu_fold{k}_s{s}"


def clips():
    """(table, two-second clips) of the training part."""
    rows, out = [], []
    for name in ("mar1", "mar2"):
        for mic in MICS:
            x, d, free = wsu.load(name, mic)
            y = np.clip(np.round(x * GAIN * 32767), -32768, 32767).astype(np.int16)
            print(name, "microphone", mic, "clipped samples", int((np.abs(x * GAIN) >= 1).sum()), flush=True)
            drone = [i for i in range(0, len(d) - 1, 2) if max(d[i], d[i + 1]) <= FAR]
            field = [i for i in range(len(d) - 1) if free[i] and free[i + 1] and i + 2 <= HALF]
            for label, js in ((1, drone), (0, field)):
                rows += [dict(source="wsu" if label else "wsu_field", recording=f"wsu:{name}", category="drone" if label else "field", label=label, second=i) for i in js]
                out += [y[i * SR:(i + 2) * SR] for i in js]
    return pd.DataFrame(rows), np.stack(out)


def weights(tt):
    """Live weights; the field clips then get the same share of their class as the Air 3 has of the drones."""
    v, y, f = a.source_weights(tt), tt.label.to_numpy(), (tt.source == "wsu_field").to_numpy()
    share = v[(tt.source == "wsu").to_numpy()].sum() / v[y == 1].sum()
    v[f] = share / (1 - share) * v[(y == 0) & ~f].sum() / f.sum()
    return v


def fit(k, s, epochs=None):
    out = folder(k, s)
    if (out / "model.pt").exists():
        return
    t, te = data.load("pool")[0], data.load("extra")[0]
    X, E = (np.load(w.OUT / f"{n}2.npy", mmap_mode="r") for n in ("pool", "extra"))
    tw, W = clips()
    fold = t.fold.to_numpy()
    tr = np.flatnonzero((fold >= 0) & (fold != k))
    use = ~te.model.isin(extra.IN_SALFORD).to_numpy() if k == a.SALFORD else np.ones(len(te), bool)
    tt = pd.concat([t.iloc[tr], te[use], tw], ignore_index=True)
    x, y = np.concatenate([X[tr], E[use], W]), tt.label.to_numpy()
    print(tw.groupby("source").size().to_dict(), "of", len(tt), flush=True)
    tag = "no_salford_models" if k == a.SALFORD else "all"
    teacher = full.Halves([data.PROCESSED / "extra_runs" / f"{tag}_{k}_s{q}.pt" for q in SEEDS])
    m = train(YamnetDetector(), x, y, ALL, epochs=epochs or a.PICK.epochs, lr=a.PICK.lr, seed=s, weights=weights(tt),
              teacher=teacher, hard=tt.source.str.startswith("wsu").to_numpy(), log=lambda q: print(q, flush=True))
    if epochs:
        return
    rng = np.random.default_rng(0)
    export(m, out, x[np.r_[rng.choice(np.flatnonzero(y == 1), 100), rng.choice(np.flatnonzero(y == 0), 100)]])
    torch.save(m.state_dict(), out / "model.pt")              # written last: marks the model as finished
    print("trained", out.name, flush=True)


# --- test -------------------------------------------------------------------
def score(x, where, k):
    """One score per second from the average of 3 two-second copies."""
    n = len(x) // SR
    z = np.mean([[d.logit(x[(i - 1) * SR:(i + 1) * SR]) for i in range(1, n)] for d in (OnnxDetector(where(k, s)) for s in SEEDS)], 0)
    return np.r_[z[:1], z]


def everything(name, where, ks):
    """Scores of one version on all test sound, cached per fold."""
    import io
    import zipfile

    import combine_scores as cs
    import soundfile as sf
    from scipy.signal import resample_poly

    from ml_project import ddl, pool
    CACHE.mkdir(exist_ok=True)
    par = Parallel(int(os.environ.get("WORKERS", 16)))

    def audio(kind, item):
        if kind == "ddl":
            with zipfile.ZipFile(ddl.ZIP) as z:
                return resample_poly(np.concatenate([sf.read(io.BytesIO(z.read(f)), dtype="float32", always_2d=True)[0][:, 0].copy() for f in item.file]), 1, 6).astype(np.float32)
        if kind == "tau":
            import librosa
            x = []
            for p, n in item:
                with zipfile.ZipFile(p) as z:
                    v, sr = sf.read(io.BytesIO(z.read(n)), dtype="float32", always_2d=True)
                x.append(librosa.resample(v[:, 0], orig_sr=sr, target_sr=SR)[:10 * SR])
            return np.concatenate(x)
        if kind == "road":
            x = [pool.first_channel(p) for p in item]
            return np.concatenate([v[:len(v) // SR * SR] for v in x])
        if kind == "flip":
            with zipfile.ZipFile(data.RAW / "dji_flip" / extra.FLIP) as z:
                return resample_poly(sf.read(io.BytesIO(z.read("dataset/" + item)), dtype="float32")[0], 1, 3).astype(np.float32)
        return wsu.load(item)[0]

    items = cs.sources()
    items["wsu"] = list(wsu.FLIGHTS)
    out = {}
    for k in ks:
        path = CACHE / f"{name}_{k}.pkl"
        if not path.exists():
            jobs = [(q, i) for q, v in items.items() for i in range(len(v))]
            got = par(delayed(lambda q, i: score(audio(q, items[q][i]), where, k))(q, i) for q, i in jobs)
            r = {q: [] for q in items}
            for (q, _), z in zip(jobs, got):
                r[q].append(z)
            r["near"] = [(s, c, z) for s, v in w.drone_streams().items() if pool.SOURCE_FOLD[s] == k
                         for (x, c), z in zip(v, par(delayed(score)(x / np.float32(32768), where, k) for x, _ in v))]
            pd.to_pickle(r, path)
            print("scored", path.stem, flush=True)
        out[k] = pd.read_pickle(path)
    return out, {"ddl": [g.distance.to_numpy().reshape(-1, 10).mean(1) for g in items["ddl"]]}


def final():
    import combine_rules as c
    from combine_memory import least
    c.SHARE, c.PER_HOUR = 0.00127, 3.0
    pos = {n: wsu.load(n)[1:] for n in wsu.FLIGHTS}
    out = {}
    for name, where in (("live recipe", full.folder), ("with Air 3", folder)):
        S, D = everything(name.replace(" ", "_"), where, a.FOLDS)
        acc, near = [], {}
        for k, q in S.items():
            r = c.Rule((2, 30), q["tau"])
            share = lambda zs: float(np.concatenate([r(z) for z in zs]).mean())  # noqa: B023, E731
            v = {"traffic": share(q["road"]), "flip field": share(q["flip"]), "tau": share(q["tau"])}
            field = []
            for n, z in zip(wsu.FLIGHTS, q["wsu"]):
                d, free = pos[n]
                on, low = r(z), least(np.where(np.isnan(d), np.inf, d), 30)
                for lo, hi in BANDS + [(25, 75)]:
                    u = (d >= lo) & (d < hi) & (low >= lo)
                    if u.sum() >= 10:
                        v[f"{n} {lo}-{hi}"] = float(on[u].mean())
                if n in ("nov", "oct"):
                    field.append(r(z[free]))
                if n == "mar2":
                    field.append(r(z[HALF + 1:1864]))
            v["held-out field"], v["held-out field, seconds"] = float(np.concatenate(field).mean()), len(np.concatenate(field))
            on, d = np.concatenate([r(z) for z in q["ddl"]]), np.concatenate(D["ddl"])
            low = np.concatenate([least(g, 30) for g in D["ddl"]])
            for lo, hi in ((0, 50), (50, 100), (100, 150)):
                v[f"ddl {lo}-{hi}"] = float(on[(d >= lo) & (d < hi) & (low >= lo)].mean())
            for s in {p[0] for p in q["near"]}:
                hit, far = [], []
                for _, close, z in (p for p in q["near"] if p[0] == s):
                    sec = np.arange(len(z))
                    hit.append(r(z)[sec >= 4 if close is None else np.abs(sec + 0.5 - close) <= 6.6])
                    if close is not None:
                        far.append(np.array([m.mean() for m in [z[np.abs(sec + 0.5 - close) > 6.7] > r.t[0]] if len(m)]))
                near[s] = float(np.concatenate(hit).mean())
                if s == "salford":
                    out.setdefault("salford beyond 100 m", {})[name] = float(np.concatenate(far).mean())
            acc.append(v)
        m = {q: float(np.mean([v[q] for v in acc])) for q in acc[0]}
        m["near"], m["near by source"] = float(np.mean(list(near.values()))), near
        m["range"] = (m["nov 25-75"] + m["oct 25-75"]) / 2
        out[name] = m
    o, n = out["live recipe"], out["with Air 3"]
    for q in o:
        print(f"{q:26s} {o[q]} > {n[q]}" if isinstance(o[q], dict) else f"{q:26s} {o[q]:.4f} > {n[q]:.4f}")
    rises = [n[f"{f} {p[0]}-{p[1]}"] > n[f"{f} {q[0]}-{q[1]}"] + 0.05 for f in ("nov", "oct") for q, p in zip(BANDS[1:], BANDS[2:])
             if f"{f} {p[0]}-{p[1]}" in n and f"{f} {q[0]}-{q[1]}" in n]
    sal = out["salford beyond 100 m"]
    print("salford beyond 100 m", sal)
    out["checks"] = {"range": n["range"] >= o["range"] + 0.10, "field": n["held-out field"] <= o["held-out field"] + 0.005,
                     "city": n["traffic"] <= o["traffic"] + 0.001 and n["flip field"] <= o["flip field"],
                     "near": n["near"] >= o["near"] - 0.03 and n["ddl 0-50"] >= o["ddl 0-50"] - 0.03,
                     "falls": not any(rises) and sal["with Air 3"] <= sal["live recipe"] + 0.10}
    out["pass"] = all(out["checks"].values())
    print("checks", out["checks"], "PASS:", out["pass"], flush=True)
    (data.ROOT / "results" / "wsu_test.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        fit(*map(int, sys.argv[2:]))
    else:
        final()
