"""Prepare "2 or 30 seconds" for the live detector, without switching it on.

Writes config/detector_2or30.json: the two-second models, an alert if the mean
of the last 2 or the last 30 scores is over its threshold. Both thresholds are
set on TAU Mobile clips from all nine recording devices, at the live rule's own
share of false time on the same audio and at most 3 false alerts per hour.
Clips of one device and place (device a) or one device, city and scene (the
others, which have too few per place) are put end to end, because 30 seconds do
not fit in a 10-second clip. Every second of the live models is scored too.

    uv run python -m ml_project.live --mic --config config/detector_2or30.json
"""
import collections
import datetime as dt
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import combine_rules as c  # noqa: E402
import combine_scores as s  # noqa: E402

from ml_project import data  # noqa: E402

CACHE = data.PROCESSED / "tau_devices.pkl"
LIVE = s.CFG["threshold_logit"]


def place(items):
    import io

    import librosa
    import soundfile as sf
    x = []
    for p, n in items:
        with zipfile.ZipFile(p) as z:
            w, sr = sf.read(io.BytesIO(z.read(n)), dtype="float32", always_2d=True)
        x.append(librosa.resample(w[:, 0], orig_sr=sr, target_sr=data.SR)[:10 * data.SR])
    return s.score(np.concatenate(x), None)


def background():
    if not CACHE.exists():
        g = collections.defaultdict(list)
        for p in sorted((data.RAW / "tau_mobile").glob("*.audio.*.zip")):
            for n in zipfile.ZipFile(p).namelist():
                if n.endswith(".wav"):
                    scene, city, where, seg, dev = n.split("/")[-1][:-4].split("-")
                    g[(dev, scene, city, where if dev == "a" else "")].append((int(seg), p, n))
        g = {k: [q[1:] for q in sorted(v)] for k, v in g.items() if len(v) >= 3}
        pd.to_pickle(list(zip(g, Parallel(16)(delayed(place)(v) for v in g.values()))), CACHE)
    return pd.read_pickle(CACHE)


def main():
    bg = background()
    dev, live, two = [k[0] for k, _ in bg], [z["live"] for _, z in bg], [z["two"] for _, z in bg]
    cost = lambda f, zs: c.cost(np.concatenate([f(z) for z in zs]), np.cumsum([0] + [len(z) for z in zs[:-1]]))  # noqa: E731
    now = lambda z: c.mean_of(z, 5) >= LIVE  # noqa: E731
    share, rate = cost(now, live)
    print(f"{sum(map(len, live)) / 3600:.1f} h; live rule: {share:.2%} of time, {rate:.1f}/h")
    c.SHARE, c.PER_HOUR = share, 3.0
    new = c.Rule((2, 30), two)
    out = {"live": [share, rate], "2 or 30": list(cost(new, two)), "thresholds": list(map(float, new.t)), "by device": {}}
    print("2 or 30:", out["2 or 30"], "thresholds", out["thresholds"])
    for q in sorted(set(dev)):
        a, b = ([z for z, w in zip(zs, dev) if w == q] for zs in (live, two))
        out["by device"][q] = {"hours": sum(map(len, a)) / 3600, "live": list(cost(now, a)), "2 or 30": list(cost(new, b))}
        print(f"   device {q}: {out['by device'][q]['hours']:.1f} h  live {cost(now, a)[0]:.2%} {cost(now, a)[1]:.1f}/h   2 or 30 {cost(new, b)[0]:.2%} {cost(new, b)[1]:.1f}/h")

    C = c.C
    for name in ("road", "flip"):
        out[name] = {"live": list(cost(now, [z[None]["live"] for z in C[name]])), "2 or 30": list(cost(new, [z[None]["two"] for z in C[name]]))}
        print(name, {k: (round(v[0], 4), round(v[1], 1)) for k, v in out[name].items()})
    import combine_memory as m
    d, lo = np.concatenate([q[1] for q in C["ddl"]]), np.concatenate([m.least(q[1], 30) for q in C["ddl"]])
    for n, f, key in (("live", now, "live"), ("2 or 30", new, "two")):
        on = np.concatenate([f(z[None][key]) for z, *_ in C["ddl"]])
        v = {"0-50 m": on[d < 50].mean(), "50-100 m, never closer": on[(d >= 50) & (d < 100) & (lo >= 50)].mean(),
             "100-150 m, never under 75": on[(d >= 100) & (d < 150) & (lo >= 75)].mean(), "50-150 m, never closer": on[(d >= 50) & (d < 150) & (lo >= 50)].mean()}
        seg = [z[None][key][g] for z, q, *_ in C["ddl"] for g in np.split(np.flatnonzero(q < 25), np.flatnonzero(np.diff(np.flatnonzero(q < 25)) > 1) + 1) if len(g) >= 5]
        w = c.delays(f, [z[None][key] for z in C["tau"]], seg, np.random.default_rng(0))
        v |= {"arrival under 25 m, caught in 2 s": (w <= 2).mean(), "in 3 s": (w <= 3).mean(), "in 5 s": (w <= 5).mean()}
        out["DDL " + n] = {k: float(q) for k, q in v.items()}
        print("DDL", n, {k: round(float(q), 2) for k, q in v.items()})
    cfg = {"model_dirs": [f"models/drone_2s_s{q}" for q in range(3)], "model": "model_int8.onnx", "clip_seconds": 2, "hop_seconds": 1.0,
           "target_fa": round(share / 2, 5), "threshold_logit": out["thresholds"][0],
           "rules": [{"seconds": n, "threshold": t} for n, t in zip((2, 30), out["thresholds"])],
           "calibrated_on": f"{sum(map(len, live)) / 3600:.1f} h of TAU Mobile, nine devices, {dt.date.today()}"}
    (data.ROOT / "config" / "detector_2or30.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (data.ROOT / "results" / "install_2or30.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
