"""Detection vs distance on Salford's real flyovers (never trained on).

The drones fly level at 10 m height and 15 m/s, so distance follows from the
time to closest approach: d = sqrt(10^2 + (15 dt)^2). Closest approach is the
500-4000 Hz energy peak at the same microphone. Caveats: the outer microphones
have an unknown sideways offset, so only the centre one (M5) is used; sound
delay (at most ~0.4 s) is ignored; and the
false-alarm rate at this site is unknown, because it has no drone-free audio.
"""
import json
import sys

import numpy as np
import torch

from ml_project import data
from ml_project.deploy import OnnxDetector
from ml_project.metrics import calibrate_threshold
from ml_project.models import DEVICE, ASTDetector, predict
from ml_project.pool import SOURCE_FOLD, closest_second

SPEED, HEIGHT = 15.0, 10.0
BINS = [0, 25, 50, 75, 100, 150, 250]


TAG = sys.argv[1] if len(sys.argv) > 1 else ""      # "_v2" tests the improved small model


def main():
    k = SOURCE_FOLD["salford"]
    t, audio = data.load("pool")
    cal = audio[np.flatnonzero(t.fold.to_numpy() == -1)]
    small = OnnxDetector(data.PROCESSED / f"export{TAG}_fold{k}", "model_int8.onnx")
    big = ASTDetector()
    big.load_state_dict(torch.load(data.PROCESSED / f"teacher_fold{k}.pt"))
    big.to(DEVICE)
    scorers = {"INT8 student": lambda w: np.array([small.logit(c / 32768) for c in w]),
               "AST teacher": lambda w: predict(big, w)}
    out = {}
    for name, score in scorers.items():
        print(name)
        out[name] = curve(score, calibrate_threshold(score(cal), 0.01))
    (data.ROOT / "results" / f"range{TAG}.json").write_text(json.dumps(out, indent=2))


def curve(score, thr):
    rows = []
    for p in sorted((data.RAW / "salford").glob("Ed_*_F15_*_M5.wav")):
        x = data.load_audio(p)
        c = closest_second(x)
        starts = range(0, len(x) - data.SR + 1, data.SR // 2)
        clips = np.stack([np.clip(np.round(x[i:i + data.SR] * 32767), -32768, 32767) for i in starts])
        for i, z in zip(starts, score(clips.astype(np.int16))):
            dt = i / data.SR + 0.5 - c
            rows.append(dict(flight=p.stem, drone=p.stem.split("_")[1], dt=dt,
                             distance=float(np.hypot(HEIGHT, SPEED * dt)), hit=bool(z >= thr)))
    d, hit = np.array([r["distance"] for r in rows]), np.array([r["hit"] for r in rows])
    drone, flight = np.array([r["drone"] for r in rows]), np.array([r["flight"] for r in rows])
    rng, out = np.random.default_rng(0), {"flights": len(set(flight)), "bins": []}
    for a, b in zip(BINS, BINS[1:]):
        m = (d >= a) & (d < b)
        if not m.any():
            continue
        # Resample whole flights: windows of one flight are not independent.
        fl, boot = np.unique(flight[m]), []
        for _ in range(2000):
            pick = rng.choice(fl, len(fl))
            boot.append(np.concatenate([hit[m & (flight == f)] for f in pick]).mean())
        lo, hi = np.percentile(boot, [2.5, 97.5])
        by = {q: float(hit[m & (drone == q)].mean()) for q in np.unique(drone[m])}
        out["bins"].append(dict(range=f"{a}-{b} m", windows=int(m.sum()), pd=float(hit[m].mean()),
                                lo=float(lo), hi=float(hi), by_drone=by))
        print(f"{a:3d}-{b:3d} m  n={m.sum():4d}  Pd {hit[m].mean():.2f} [{lo:.2f}-{hi:.2f}]  "
              + "  ".join(f"{q} {v:.2f}" for q, v in by.items()))
    return out


if __name__ == "__main__":
    main()
