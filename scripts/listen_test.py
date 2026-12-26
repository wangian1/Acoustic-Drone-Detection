"""Two ways to hear further without training: longer averages and 8 microphones.

Every rule is compared at the same 3 false alerts per hour. The alert score is
the mean of the last N seconds (fewer at the start, but at least 5).

Distance: DDL, 0-249 m, which the live model never heard. Near: continuous
held-out drones and Salford passes, scored by the fold models that never heard
them. False alerts: TAU Mobile clips from one place, put end to end (never
trained on; the joins are not seamless), with TUT held-out scenes as a check.
"5 or 20" alerts if either average is over its own threshold, both raised so
that together they stay at 3 per hour.

Microphones: DDL has 8. "vote" averages the 8 scores, "sum" adds the signals,
"align" first shifts each microphone to match the first (delay found from the
sound itself, GCC-PHAT). Their false alarms can only be estimated: thresholds
are moved by the change at the top 1% of the DJI Flip set's background, where 8
of 16 microphones are used. The live model trained on part of that background.

Fixed beforehand: a change is worth using if time in alert on DDL at 50-150 m
rises by at least 0.05, and 0-50 m (and, for averages, the near test) falls by
at most 0.03. DDL has no drone-free sound, so rumble may flatter any rule;
the live model showed no sign of that (scripts/rumble_test.py).
"""
import collections
import io
import json
import sys
import zipfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402
import install_average as ia  # noqa: E402
import two_seconds as two  # noqa: E402

from ml_project import data, ddl, extra, pool  # noqa: E402
from ml_project.deploy import OnnxDetector, load_config, load_detector  # noqa: E402

SR, WINDOWS, TARGET, MIN = data.SR, (5, 10, 15, 20, 30), 3, 5
CFG = load_config(data.ROOT / "config" / "detector_v3.json")
CACHE = data.PROCESSED / "listen_test.pkl"
BINS = [(0, 50), (50, 100), (100, 150), (150, 250)]


def live(x):
    det = load_detector(CFG, data.ROOT)
    return np.array([det.logit(x[i:i + SR]) for i in range(0, len(x) - SR + 1, SR)])


def folds(x, ks):
    """{fold: scores of its average of 3}"""
    return {k: a.logits([OnnxDetector(a.folder(k, s)) for s in a.SEEDS], x).mean(0) for k in ks}


# --- microphones ------------------------------------------------------------
def align(x, most=48):
    """Sum of the rows of x (mics, samples), each shifted to match the first."""
    n = 2 * x.shape[1]
    X = np.fft.rfft(x, n)
    hz = np.fft.rfftfreq(n, 1 / SR)
    C = X * np.conj(X[:1])
    C = np.where((hz > 150) & (hz < 6000), C / (np.abs(C) + 1e-12), 0)
    c = np.fft.irfft(C, n)
    lag = np.argmax(np.concatenate([c[:, -most:], c[:, :most + 1]], 1), 1) - most
    return np.fft.irfft((X * np.exp(2j * np.pi * hz * lag[:, None] / SR)).sum(0), n)[:x.shape[1]] / len(x)


def mics(det, x):
    """Scores of one second from 8 microphones: 8 singles, vote, sum, align."""
    one = [det.logit(c) for c in x]
    return [*one, float(np.mean(one)), det.logit(x.mean(0)), det.logit(align(x))]


def ddl_piece(g):
    """(scores, distance) of consecutive seconds; g holds a multiple of ten files."""
    det, out = load_detector(CFG, data.ROOT), []
    with zipfile.ZipFile(ddl.ZIP) as z:
        x = np.concatenate([sf.read(io.BytesIO(z.read(n)), dtype="float32", always_2d=True)[0] for n in g.file])
    x = resample_poly(x, 1, 6, axis=0).T
    for i in range(len(g) // 10):
        out.append(mics(det, x[:, i * SR:(i + 1) * SR]))
    return np.array(out), g.distance.to_numpy().reshape(-1, 10).mean(1)


def flip_piece(paths):
    det = load_detector(CFG, data.ROOT)
    with zipfile.ZipFile(data.RAW / "dji_flip" / extra.FLIP) as z:
        x = np.stack([resample_poly(sf.read(io.BytesIO(z.read("dataset/" + p)), dtype="float32")[0], 1, 3) for p in paths])
    return np.array([mics(det, x[:, i:i + SR]) for i in range(0, x.shape[1] - SR + 1, SR)])


# --- background and near drones ---------------------------------------------
def tau_place(items):
    zs = {}
    x = []
    for p, n in items:
        w, sr = sf.read(io.BytesIO(zs.setdefault(p, zipfile.ZipFile(p)).read(n)), dtype="float32", always_2d=True)
        x.append(librosa.resample(w[:, 0], orig_sr=sr, target_sr=SR)[:10 * SR])
    x = np.concatenate(x)
    return {"live": live(x), **folds(x, a.FOLDS)}


def collect():
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    par, out = Parallel(12), {}
    pieces = []
    for r, g in enumerate(ddl.runs(ddl.files())):
        g = g.iloc[:len(g) // 10 * 10]
        pieces += [(r, g.iloc[i:i + 300]) for i in range(0, len(g), 300)]
    got, by = Parallel(6)(delayed(ddl_piece)(g) for _, g in pieces), collections.defaultdict(list)
    for (r, _), v in zip(pieces, got):
        by[r].append(v)
    out["ddl"] = [(np.concatenate([q[0] for q in v]), np.concatenate([q[1] for q in v])) for v in by.values()]
    print("scored DDL", flush=True)
    with zipfile.ZipFile(data.RAW / "dji_flip" / extra.FLIP) as z:
        t = pd.read_csv(io.BytesIO(z.read("dataset/metadata/files.csv")))
    t = t[t.relative_path.str.contains("real_background") & (t.channel_index % 2 == 0)].sort_values("channel_index")
    out["flip"] = Parallel(6)(delayed(flip_piece)(list(g.relative_path)) for _, g in t.groupby("recording_id"))
    print("scored Flip background", flush=True)
    place = collections.defaultdict(dict)
    for p in sorted((data.RAW / "tau_mobile").glob("*.audio.*.zip")):
        for n in zipfile.ZipFile(p).namelist():
            if n.endswith("-a.wav"):
                q = n.split("/")[-1].split("-")
                place[tuple(q[:3])][int(q[3])] = (p, n)
    items = [[v[i] for i in sorted(v)] for v in place.values() if len(v) >= 3]
    out["tau"] = par(delayed(tau_place)(v) for v in items)
    print("scored TAU", flush=True)
    t, _ = data.load("pool")
    out["tut"] = par(delayed(lambda k, x: (k, folds(x, [k])[k]))(k, x) for k, x in ia.tut_runs(t) if len(x) >= 10 * SR)
    out["near"] = [(s, par(delayed(lambda x, c, k: (folds(x / 32768, [k])[k], c))(x, c, pool.SOURCE_FOLD[s]) for x, c in v))
                   for s, v in two.drone_streams().items()]
    pd.to_pickle(out, CACHE)
    return out


# --- rules ------------------------------------------------------------------
def mean_of(z, n):
    """Mean of the last n scores at each second from MIN - 1 on."""
    c = np.r_[0, np.cumsum(z)]
    i = np.arange(MIN, len(z) + 1)
    return (c[i] - c[np.maximum(0, i - n)]) / np.minimum(i, n)


def alerts(on):
    """False alerts per hour from a list of on/off arrays."""
    return sum(int(o[0]) + int((o[1:] & ~o[:-1]).sum()) for o in on) / (sum(map(len, on)) / 3600)


def threshold(rs, target):
    lo, hi = float(np.median(np.concatenate(rs))), max(float(r.max()) for r in rs) + 1e-3
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if alerts([r >= mid for r in rs]) <= target else (mid, hi)
    return hi


def make_rule(name, bg):
    """A function: scores -> on/off per second, at TARGET false alerts per hour on `bg`."""
    ns = [int(q) for q in name.split(" or ")]
    rs = {n: [mean_of(z, n) for z in bg] for n in ns}
    both = lambda t: lambda z: np.any([mean_of(z, n) >= t[n] for n in ns], 0)  # noqa: E731
    lo, hi = TARGET / 4, TARGET
    if len(ns) == 1:
        return both({ns[0]: threshold(rs[ns[0]], TARGET)})
    for _ in range(12):
        q = (lo + hi) / 2
        f = both({n: threshold(rs[n], q) for n in ns})
        lo, hi = (q, hi) if alerts([f(z) for z in bg]) <= TARGET else (lo, q)
    return both({n: threshold(rs[n], lo) for n in ns})


def by_distance(on, dist):
    on, d = np.concatenate(on), np.concatenate(dist)
    return {**{f"{lo}-{hi} m": float(on[(d >= lo) & (d < hi)].mean()) for lo, hi in BINS},
            "50-150 m": float(on[(d >= 50) & (d < 150)].mean())}


def gain(new, old, dist, n=4000):
    """95% interval of the change at 50-150 m, resampling whole DDL stretches."""
    rng, D = np.random.default_rng(0), []
    for x, y, d in zip(new, old, dist):
        m = (d >= 50) & (d < 150)
        if m.any():
            D.append(((x[m].astype(float) - y[m]).sum(), m.sum()))
    D = np.array(D)
    b = [D[rng.integers(0, len(D), len(D))].sum(0) for _ in range(n)]
    return [float(v) for v in np.percentile([q[0] / q[1] for q in b], [2.5, 97.5])]


def main():
    c = collect()
    runs = [(z, d) for z, d in c["ddl"] if len(z) >= MIN]
    dist = [d[MIN - 1:] for _, d in runs]
    hours = sum(len(z["live"]) for z in c["tau"]) / 3600
    print(f"DDL {sum(map(len, dist))} s in {len(runs)} stretches; TAU {hours:.1f} h; TUT {sum(len(z) for _, z in c['tut']) / 3600:.1f} h")
    out = {"averages": {}, "microphones": {}}

    base = None
    for name in [*map(str, WINDOWS), "5 or 15", "5 or 20", "5 or 30"]:
        f = make_rule(name, [z["live"] for z in c["tau"]])
        fk = {k: make_rule(name, [z[k] for z in c["tau"]]) for k in a.FOLDS}
        on = [np.stack([f(z[:, m]) for m in range(8)]).mean(0) for z, _ in runs]          # mean over the 8 single microphones
        near = {}
        for s, v in c["near"]:
            hit = []
            for z, close in v:
                if len(z) >= MIN:
                    sec = np.arange(MIN - 1, len(z))
                    hit.append(fk[pool.SOURCE_FOLD[s]](z)[np.ones(len(sec), bool) if close is None else np.abs(sec + 0.5 - close) <= 6.6])
            near[s] = float(np.concatenate(hit).mean())
        r = {**by_distance(on, dist), "near": float(np.mean(list(near.values()))), "near by source": near,
             "tut per hour": alerts([fk[k](z) for k, z in c["tut"] if len(z) >= MIN])}
        base = base or (r, on)
        r["gain_95"] = gain(on, base[1], dist)
        r["worth"] = r["50-150 m"] >= base[0]["50-150 m"] + 0.05 and r["0-50 m"] >= base[0]["0-50 m"] - 0.03 and r["near"] >= base[0]["near"] - 0.03
        out["averages"][name] = r
        print(f"mean of {name:8s} " + "  ".join(f"{b} {r[b]:.3f}" for b in [*(f'{lo}-{hi} m' for lo, hi in BINS), "50-150 m"])
              + f"  | near {r['near']:.3f} salford {near['salford']:.2f} | TUT {r['tut per hour']:.1f}/h | change 95% [{r['gain_95'][0]:+.2f}, {r['gain_95'][1]:+.2f}] {'WORTH IT' if r['worth'] else ''}", flush=True)

    flip = [np.stack([mean_of(z[:, m], 5) for m in range(z.shape[1])]) for z in c["flip"]]
    flip = np.concatenate(flip, 1)
    top = np.quantile(flip, 0.99, axis=1)
    thr = threshold([mean_of(z["live"], 5) for z in c["tau"]], TARGET)
    base = None
    for name, ms in (("one", list(range(8))), ("vote", [8]), ("sum", [9]), ("align", [10])):
        for adjust in (False, True):
            t = {m: thr + (top[m] - top[:8].mean() if adjust and name != "one" else 0) for m in ms}
            on = [np.stack([mean_of(z[:, m], 5) >= t[m] for m in ms]).mean(0) for z, _ in runs]
            if name == "one":
                base = (by_distance(on, dist), on)
            r = by_distance(on, dist) | {"threshold": float(np.mean(list(t.values()))), "gain_95": gain(on, base[1], dist),
                                         "flip background flagged": float(np.mean([(flip[m] >= t[m]).mean() for m in ms]))}
            r["worth"] = adjust and r["50-150 m"] >= base[0]["50-150 m"] + 0.05 and r["0-50 m"] >= base[0]["0-50 m"] - 0.03
            out["microphones"][f"{name}{', adjusted' if adjust else ''}"] = r
            print(f"{name:6s}{'adjusted' if adjust else 'same thr':9s} thr {r['threshold']:.2f} " + "  ".join(f"{b} {r[b]:.3f}" for b in [*(f'{lo}-{hi} m' for lo, hi in BINS), "50-150 m"])
                  + f"  | background {r['flip background flagged']:.4f} | change 95% [{r['gain_95'][0]:+.2f}, {r['gain_95'][1]:+.2f}] {'WORTH IT' if r['worth'] else ''}", flush=True)
    (data.ROOT / "results" / "listen_test.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
