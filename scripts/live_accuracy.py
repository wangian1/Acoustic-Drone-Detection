"""One accuracy figure for the live detector, on sound its models never trained on.

The live program itself (config/detector.json, its rules, thresholds and quiet
cutoff) listens to each recording from start to end. Every second in which an
alert was possible counts: with a drone it should be in alert, without one not.

  drone      Berne (8 flights), DDL (2 drones), Western Sydney (4 flights)
  no drone   IDMT-Traffic, Western Sydney field sound, FSD50K everyday sounds
             (mostly the kinds that fool it: engines, tools, insects, wind)

Fixed before the first run:
  detection     share of drone seconds in alert, at most 50 m away (main figure), 100 m and 150 m
  quiet         share of drone-free seconds without an alert
  accuracy      (detection + quiet) / 2, each the plain mean of its three sets,
                so neither the biggest set nor the more common class decides
  95% range     whole recordings drawn again at random within each set, 2000 times
TAU city sound is shown apart: the thresholds were set on it.

Kept from earlier tests: Western Sydney is amplified by 40 dB, as its level is
below the quiet cutoff; its drone-free stretches start afresh. Short clips of
traffic and FSD50K are put end to end. Caveats: DDL helped to choose the alert
rule, and distances are horizontal for Berne.

    uv run --no-sync python scripts/live_accuracy.py
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import berne_test as berne  # noqa: E402
import combine_scores as cs  # noqa: E402

from ml_project import data, ddl, noise, pool, wsu  # noqa: E402
from ml_project.deploy import load_config  # noqa: E402
from ml_project.live import CONFIG, Detector  # noqa: E402

SR, LIMITS = data.SR, (50, 100, 150)
DRONE, FREE = ("berne", "ddl", "sydney"), ("traffic", "sydney field", "everyday")


def listen(x):
    """(second, alert, margin over the nearest threshold) as the live program runs."""
    det, rows = Detector(load_config(CONFIG)), []
    for s in range(len(x) // SR):
        det.push(x[s * SR:(s + 1) * SR])
        r = det.check()
        if r and any(m is not None for m in r["means"]):
            rows.append((s, r["alert"], max(m - t for m, (_, t) in zip(r["means"], det.rules) if m is not None)))
    return pd.DataFrame(rows, columns=["second", "alert", "margin"])


def mono(raw):
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return resample_poly(x[:, 0], SR, sr).astype(np.float32)


def run(kind, name, item):
    """Result table of one recording; distance is NaN without a drone."""
    dist = None
    if kind == "berne":
        with zipfile.ZipFile(berne.ZIP) as z:
            x, g = mono(z.read(item[2])), pd.read_csv(io.BytesIO(z.read(item[3])))
        q = g.assign(d=np.hypot(g.X, g.Y)).groupby(g.time.astype(int)).d.mean()
        dist = q.reindex(range(len(x) // SR)).to_numpy()
    elif kind == "ddl":
        with zipfile.ZipFile(ddl.ZIP) as z:
            x = resample_poly(np.concatenate([sf.read(io.BytesIO(z.read(f)), dtype="float32", always_2d=True)[0][:, 0].copy() for f in item.file]), 1, 6)
        dist = item.distance.to_numpy().reshape(-1, 10).mean(1)
    elif kind == "sydney":
        x, dist, free = wsu.load(item)
        x = np.clip(x * 100, -1, 1)
        at = np.flatnonzero(free)
        out = [listen(x).assign(kind="sydney", recording=name, distance=lambda t: dist[t.second])]
        out[0] = out[0][out[0].distance.notna()]
        for i, g in enumerate(np.split(at, np.flatnonzero(np.diff(at) > 1) + 1)):
            out.append(listen(x[g[0] * SR:(g[-1] + 1) * SR]).assign(kind="sydney field", recording=f"{name} {i}", distance=np.nan))
        return pd.concat(out)
    elif kind == "traffic":
        x = np.concatenate([v[:len(v) // SR * SR] for v in map(pool.first_channel, item)])
    elif kind == "everyday":
        fsd = noise.SplitZip(noise.FSD / "FSD50K.dev_audio")
        x = np.concatenate([mono(fsd.read(f"FSD50K.dev_audio/{k}.wav")) for k in item])
    else:
        x = []
        for p, n in item:
            with zipfile.ZipFile(p) as z:
                x.append(mono(z.read(n))[:10 * SR])
        x = np.concatenate(x)
    t = listen(x.astype(np.float32)).assign(kind=kind, recording=name)
    return t.assign(distance=np.nan if dist is None else dist[t.second])


def jobs():
    s = cs.sources()
    ids = [k for k, _ in noise.fsd_choice(np.random.default_rng(0))]
    ids = [ids[i] for i in np.random.default_rng(1).permutation(len(ids))]
    return ([("berne", p[0], p) for p in berne.pieces()] + [("ddl", f"{g.session.iloc[0]}:{g.n.iloc[0]}", g) for g in s["ddl"]]
            + [("sydney", n, n) for n in wsu.FLIGHTS] + [("traffic", str(i), v) for i, v in enumerate(s["road"])]
            + [("everyday", str(i), ids[i:i + 40]) for i in range(0, len(ids), 40)] + [("city", str(i), v) for i, v in enumerate(s["tau"])])


def measure(counts, limit):
    """counts: {(set, limit or None): (alerts, seconds)}"""
    hit = {k: counts[k, limit][0] / counts[k, limit][1] for k in DRONE}
    calm = {k: 1 - counts[k, None][0] / counts[k, None][1] for k in FREE}
    a, b = np.mean(list(hit.values())), np.mean(list(calm.values()))
    return (a + b) / 2, a, b, hit, calm


def main():
    t = pd.concat(Parallel(8, verbose=1)(delayed(run)(*j) for j in jobs()), ignore_index=True)
    t.to_pickle(data.PROCESSED / "live_accuracy.pkl")
    tab = {}
    for k in DRONE + FREE:
        for m in LIMITS if k in DRONE else (None,):
            q = t[(t.kind == k) & (t.distance <= m if m else True)]
            tab[k, m] = q.groupby("recording").alert.agg(["sum", "size"]).to_numpy(float)
    rng, out = np.random.default_rng(0), {}
    for m in LIMITS:
        acc, a, b, hit, calm = measure({k: v.sum(0) for k, v in tab.items()}, m)
        boot = [measure({k: v[rng.integers(len(v), size=len(v))].sum(0) for k, v in tab.items()}, m)[0] for _ in range(2000)]
        auc = np.mean([roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])
                       for p in (t[(t.kind == k) & (t.distance <= m)].margin for k in DRONE) for n in (t[t.kind == k].margin for k in FREE)])
        out[f"within {m} m"] = dict(accuracy=acc, range95=list(np.percentile(boot, [2.5, 97.5])), detection=a, quiet=b, auc=auc, by_set=hit | calm)
    hours = t.groupby("kind").size() / 3600
    alerts = t.groupby(["kind", "recording"]).alert.apply(lambda v: int((np.diff(np.r_[0, v.astype(int)]) == 1).sum())).groupby("kind").sum()
    out["hours"] = hours.to_dict()
    out["false alerts per hour"] = {k: alerts[k] / hours[k] for k in FREE + ("city",)}
    out["city, thresholds set on it"] = 1 - t[t.kind == "city"].alert.mean()
    out["seconds"] = {f"{k} {m or ''}".strip(): int(v[:, 1].sum()) for (k, m), v in tab.items()}
    out["recordings"] = {f"{k} {m or ''}".strip(): len(v) for (k, m), v in tab.items()}
    print(json.dumps(out, indent=1, default=float))
    (data.ROOT / "results" / "live_accuracy.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
