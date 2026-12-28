"""The current live program (config/detector.json) on the Berne flights, by GPS distance.

berne_test.py scored the previous version. Here the live program itself runs on
microphone 1 of all 8 flights, starting afresh in every 30-second piece, with
its own rules, thresholds and quiet cutoff. Nothing is tuned. Seconds count from
the moment an alert is possible. Distances are horizontal, and every second
counts as "drone". The set has no drone-free sound, so it says nothing about
false alarms.

    uv run --no-sync python scripts/berne_live.py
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
from ml_project.live import CONFIG, Detector  # noqa: E402

SR, BINS = data.SR, [0, 25, 50, 100, 150, 500]


def piece(p):
    flight, _, wav, csv = p
    with zipfile.ZipFile(b.ZIP) as z:
        x, sr = sf.read(io.BytesIO(z.read(wav)), dtype="float32", always_2d=True)
        g = pd.read_csv(io.BytesIO(z.read(csv)))
    x = resample_poly(x[:, 0], 1, sr // SR).astype(np.float32)
    det, rows = Detector(load_config(CONFIG)), []
    for s in range(len(x) // SR):
        det.push(x[s * SR:(s + 1) * SR])
        r, q = det.check(), g[(g.time >= s) & (g.time < s + 1)]
        if r and any(m is not None for m in r["means"]):
            rows.append((flight, float(np.hypot(q.X.mean(), q.Y.mean())), r["alert"], r["ms"]))
    return rows


def main():
    t = pd.DataFrame(sum(Parallel(8)(delayed(piece)(p) for p in b.pieces()), []), columns=["flight", "distance", "alert", "ms"])
    t["bin"] = pd.cut(t.distance, BINS, right=False, labels=[f"{x}-{y} m" for x, y in zip(BINS, BINS[1:])])
    g = t.groupby("bin", observed=True).agg(alert=("alert", "mean"), seconds=("alert", "size"), flights=("flight", "nunique"))
    f = t.groupby(["flight", "bin"], observed=True).alert.mean().unstack()
    near = t[t.distance < 50]
    print(g.round(3), f.round(2), f"0-50 m {near.alert.mean():.3f}, no distance {t.distance.isna().sum()}", sep="\n")
    out = {"by_distance": g.to_dict("index"), "0-50 m": near.alert.mean(), "by_flight": f.T.to_dict()}
    (data.ROOT / "results" / "berne_live.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
