"""Does the time-difference method point at the drone? Berne flights, GPS truth.

Fraunhofer's array: 8 microphones in a 15 cm cube (positions from arXiv
2605.31329, table 1), here at 16 kHz as in the live program. Also with 4 of the
8, about the corners of a square seen from above, as a cheap array would have.

The array was not pointing north as the dataset says: every flight is off by
the same angle. That one angle, the frequency band and the averaging time are
set on 3 flights (DEV) and then scored once on the 5 others.

Channels 6 and 7 are swapped against the published table. Found after a first run
of this test, in which 4 microphones did badly, but on the DEV flights alone:
swapping cuts the median timing error from 28 to 14 microseconds, no other swap
helps, and positions fitted freely to the sound move to each other's places.

Error = angle between estimate and GPS azimuth, per second, only where the
drone is at least 10 m away horizontally (overhead, azimuth means little).
"In alert" = the live detector, on microphone 1, is in alert at that second;
it starts afresh in every 30-second piece. Elevation has no truth here.

    uv run --no-sync python scripts/direction_test.py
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

sys.path.insert(0, str(Path(__file__).parent))
import berne_test as b  # noqa: E402

from ml_project import data  # noqa: E402
from ml_project.deploy import load_config  # noqa: E402
from ml_project.direction import Finder, gap  # noqa: E402
from ml_project.live import CONFIG, Detector  # noqa: E402

SR = data.SR
MICS = np.array([[.05625, .0375, .15], [0, .09, .15], [.01875, .15, .1145], [.05625, .15, .009],
                 [.15, .15, .075], [.15, .01875, .15], [.13125, .075, .009], [0, 0, 0]])          # 6 and 7 swapped, see above
ARRAYS = {"8 microphones": list(range(8)), "4 microphones": [7, 5, 4, 2]}
DEV = ["Phantom4-static-flight 11-42", "Phantom4-linear flight-01 12-38", "Mavic static flights 02 15-48"]
BANDS, AVERAGES = [(200, 2000), (300, 4000), (500, 6000), (1000, 7500), (200, 7500)], (1, 3, 5)
BINS = [10, 25, 50, 100, 150, 500]


def piece(p, bands):
    """Truth, alert and maps for every second of one 30-second piece; bands = {array: [band, ...]}."""
    flight, k, wav, csv = p
    with zipfile.ZipFile(b.ZIP) as z:
        x, sr = sf.read(io.BytesIO(z.read(wav)), dtype="float32", always_2d=True)
        g = pd.read_csv(io.BytesIO(z.read(csv)))
    x = resample_poly(x, 1, sr // SR).astype(np.float32)
    find = {(a, q): Finder(MICS[ARRAYS[a]], SR, band=q) for a in bands for q in bands[a]}
    det, rows, maps = Detector(load_config(CONFIG)), [], {q: [] for q in find}
    for s in range(len(x) // SR):
        c, q = x[s * SR:(s + 1) * SR], g[(g.time >= s) & (g.time < s + 1)]
        det.push(c[:, 0])
        r = det.check()
        rows.append(dict(flight=flight, piece=k, second=s, alert=bool(r and r["alert"]),
                         distance=np.hypot(q.X.mean(), q.Y.mean()), azimuth=np.degrees(np.arctan2(q.Y.mean(), q.X.mean())) % 360))
        for i, f in find.items():
            maps[i].append(f.map(c[:, ARRAYS[i[0]]]))
    return rows, {i: np.array(v, np.float32) for i, v in maps.items()}


def run(pieces, bands):
    got = Parallel(10)(delayed(piece)(p, bands) for p in pieces)
    return pd.DataFrame(sum((g[0] for g in got), [])), [g[1] for g in got]


def estimates(maps, key, m):
    """Azimuth per second from the mean of the last m maps of the piece."""
    f, out = Finder(MICS[ARRAYS[key[0]]], SR, band=key[1]), []
    for v in maps:
        out += [f.best(v[key][max(0, i - m + 1):i + 1].mean(0))[::2] for i in range(len(v[key]))]
    return np.array(out).T


def middle(a):
    """Circular median angle, in whole degrees."""
    return float(min(range(360), key=lambda c: np.abs(gap(a, c)).mean()))


def summary(e, use):
    e = np.abs(e[use])
    return {"seconds": int(use.sum()), "median error": float(np.median(e)), "within 15 degrees": float((e <= 15).mean()),
            "within 30 degrees": float((e <= 30).mean())} if use.sum() >= 20 else {"seconds": int(use.sum())}


def main():
    pieces, out = b.pieces(), {"dev flights": DEV, "choice": {}, "test": {}}
    t, maps = run([p for p in pieces if p[0] in DEV], {a: BANDS for a in ARRAYS})
    far = (t.distance >= BINS[0]).to_numpy()
    for a in ARRAYS:
        best = None
        for q in BANDS:
            for m in AVERAGES:
                z, _ = estimates(maps, (a, q), m)
                turn = middle((t.azimuth - z)[far])
                e = gap(z + turn, t.azimuth)
                s = np.mean([(np.abs(e[far & (t.flight == f)]) <= 15).mean() for f in DEV])       # flights count equally
                print(f"dev {a} {q} {m} s: turn {turn:.0f}, within 15 degrees {s:.3f}", flush=True)
                if best is None or s > best[0]:
                    best = (s, q, m, turn)
        out["choice"][a] = dict(zip(("dev within 15 degrees", "band", "seconds", "turn"), best))
    t, maps = run([p for p in pieces if p[0] not in DEV], {a: [out["choice"][a]["band"]] for a in ARRAYS})
    t["bin"] = pd.cut(t.distance, BINS, right=False, labels=[f"{x}-{y} m" for x, y in zip(BINS, BINS[1:])])
    far = (t.distance >= BINS[0]).to_numpy()
    for a, c in out["choice"].items():
        z, agree = estimates(maps, (a, c["band"]), c["seconds"])
        e = gap(z + c["turn"], t.azimuth).to_numpy()
        r = {"all": summary(e, far), "in alert": summary(e, far & t.alert), "not in alert": summary(e, far & ~t.alert)}
        r |= {str(q): summary(e, (t.bin == q).to_numpy()) for q in t.bin.cat.categories}
        r |= {f"{q}, in alert": summary(e, (t.bin == q).to_numpy() & t.alert) for q in t.bin.cat.categories}
        r |= {f: summary(e, far & (t.flight == f).to_numpy()) | {"signed median": float(np.median(e[far & (t.flight == f)]))} for f in t.flight.unique()}
        # what a detector-blind guess would score: always the most common direction of each flight
        g = np.concatenate([gap(middle(v.azimuth[v.distance >= BINS[0]]), v.azimuth) for _, v in t.groupby("flight", sort=False)])
        r["guess: each flight's usual direction"] = summary(g, far)
        out["test"][a] = r
        print(a, c, "\n" + pd.DataFrame(r).T.round(3).to_string(), flush=True)
    (data.ROOT / "results" / "direction_test.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
