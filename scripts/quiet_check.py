"""Is the silence cutoff in live.py too high, and is a lower one safe?

live.py skips seconds that are nearly silent. The old cutoff (1e-4, -80 dBFS)
also skipped real drone sound from a quiet microphone (Berne flights). Here
drone-free TAU Mobile clips are turned down to very low levels, rounded to 16
bits like a real recording (at 16 kHz, or at 48 kHz and then resampled), and scored by the live model without any cutoff.
The rule, fixed beforehand: a level is safe if it gives no more than twice the
live target of 3 false alerts per hour. Bare rounding noise is scored too.

Result: levels below the old cutoff are not safe, so it stays. Second question:
what should a skipped second count as in the 5-second mean? The old -20 can
block an alert for five seconds. Tried, against the same limit at every level:
"left out" (mean of the rest, at least 3 of 5 needed) and "background" (-6.2,
the median score of ordinary background). "left out" broke the limit at one
level (6.6 per hour); "background" kept to it everywhere and is now in live.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402

from ml_project import data  # noqa: E402
from ml_project.deploy import load_config, load_detector  # noqa: E402
from ml_project.live import QUIET, QUIET_LOGIT  # noqa: E402

SR, N, LEVELS = data.SR, 3000, [None, -70, -75, -78, -79, -80, -81, -82, -84, -86, -88, -90, -95, -100]
CFG = load_config(data.ROOT / "config" / "detector_v3.json")
OUT = data.ROOT / "results" / "quiet_check.json"
TAU = data.PROCESSED / "two_seconds" / "tau.npy"


def quiet(x, level, up=1):
    """x at `level` dBFS, rounded to 16 bits at `up` x 16 kHz. None keeps it as it is."""
    x = x / 32768 if x.dtype == np.int16 else x
    if level is None:
        return x.astype(np.float32)
    x = x - x.mean()
    x = x * 10 ** (level / 20) / max(x.std(), 1e-9) * 32768
    x = np.round(x) if up == 1 else resample_poly(np.round(resample_poly(x, up, 1)), 1, up)
    return (x / 32768).astype(np.float32)


def rules(z, skip):
    """5-second means under each way of counting skipped seconds. -inf: no alert possible."""
    def roll(v):
        return np.lib.stride_tricks.sliding_window_view(v, 5, axis=1)
    n = roll((~skip).astype(float)).sum(-1)
    left = np.where(n >= 3, roll(np.where(skip, 0, z)).sum(-1) / np.maximum(n, 1), -np.inf)
    return {"old -20": roll(np.where(skip, -20.0, z)).mean(-1), "left out": left,
            "background": roll(np.where(skip, QUIET_LOGIT, z)).mean(-1)}


def score(idx, level, up):
    tau, det = np.load(TAU, mmap_mode="r"), load_detector(CFG, data.ROOT)
    z, s = [], []
    for i in idx:
        x = quiet(np.asarray(tau[i]), level, up)
        w = x[:10 * SR].reshape(10, SR)
        z.append([det.logit(c) for c in w])
        s.append(w.std(1))
    return np.array(z), np.array(s)


def main():
    thr, out = CFG["threshold_logit"], {"levels": {}, "rounding_noise": {}}
    pick = np.random.default_rng(0).permutation(len(np.load(TAU, mmap_mode="r")))[:N]
    for up, lev in [(1, v) for v in LEVELS] + [(3, v) for v in LEVELS[1:]]:
        got = Parallel(data.WORKERS)(delayed(score)(q, lev, up) for q in np.array_split(pick, 24))
        z = np.concatenate([g[0] for g in got])
        skip = np.concatenate([g[1] for g in got]) <= QUIET
        r = a.rolling(z, "mean of 5")
        out["levels"][f"{lev} dBFS, {16 * up} kHz"] = v = {"alerts_per_hour": a.alerts_per_hour(r, thr), "time_in_alert": float((r >= thr).mean()),
                                       "median_logit": float(np.median(z)), "skipped": float(skip.mean()),
                                       **{k: a.alerts_per_hour(q, thr) for k, q in rules(z, skip).items()}}
        print(f"{16 * up} kHz, level", lev, {k: round(q, 4) for k, q in v.items()}, flush=True)
    det, rng = load_detector(CFG, data.ROOT), np.random.default_rng(0)
    for sd in (0.2, 0.3, 0.5, 1.0):        # noise in units of the last bit
        z = [det.logit((np.round(rng.normal(size=SR) * sd) / 32768).astype(np.float32)) for _ in range(200)]
        out["rounding_noise"][str(sd)] = float(np.max(z))
        print(f"rounding noise {sd} bit: highest logit {max(z):.2f} (alert needs {thr:.2f})")
    OUT.write_text(json.dumps(out, indent=2) + "\n")


def berne():
    """Drone time in alert on the Berne flights, from berne_test.py's saved scores."""
    thr, out = CFG["threshold_logit"], json.loads(OUT.read_text())
    out["cutoffs"] = {}
    t = pd.read_csv(data.PROCESSED / "berne_scores.csv")
    rms = 10 ** (t.level / 20)
    t["bin"] = pd.cut(t.distance, [0, 50, 100, 150, 500], right=False)
    for c in (1e-4, 5e-5, 3e-5, 1e-5):
        t["z"] = np.where(rms > c, t.logit, -20.0)
        m = t.groupby(["flight", "piece"]).z.transform(lambda v: v.rolling(5).mean())
        k = m.notna()
        al = (m[k] >= thr).groupby(t.bin[k], observed=True).mean()
        out["cutoffs"][str(c)] = {"berne_skipped": float((rms <= c).mean()), "alert": float((m[k] >= thr).mean()),
                                  **{str(b): float(v) for b, v in al.items()}}
        print("Berne, cutoff", c, {q: round(v, 3) for q, v in out["cutoffs"][str(c)].items()})
    got = {}
    for _, g in t.groupby(["flight", "piece"]):
        g = g.sort_values("second")
        for k, r in rules(g.logit.to_numpy()[None], 10 ** (g.level.to_numpy()[None] / 20) <= QUIET).items():
            got.setdefault(k, []).append(pd.DataFrame({"alert": r[0] >= thr, "bin": g.bin.to_numpy()[4:]}))
    for k, v in got.items():
        v = pd.concat(v)
        out["cutoffs"][k] = {"alert": float(v.alert.mean()), **{str(b): float(q) for b, q in v.groupby("bin", observed=True).alert.mean().items()}}
        print("Berne, skipped second counts as", k, {q: round(w, 3) for q, w in out["cutoffs"][k].items()})
    OUT.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:] != ["berne"]:       # "berne" repeats only the short second part
        main()
    berne()
