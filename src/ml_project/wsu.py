"""Western Sydney flights: a DJI Air 3 with GPS, and field sound without a drone.

CC BY-SA 4.0, arXiv 2508.00307. Four flights, two places; recorder 1, microphone 1.
Audio and flight log are matched with the dataset's own alignment_params.json.
Distances are straight-line, from the point the reference flight hovered over.
Drone-free: the tail of March flight 2 (given by the dataset), and in every
flight the time before take-off, up to 15 s before the log is matched.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from .data import SR

ROOT = Path.home() / "uav-acoustic-dataset" / "dataset"
FLIGHTS = {"mar1": "training/Mar_18_2025/flight_1", "mar2": "test_2/Mar_18_2025/flight_2",
           "nov": "training/Nov_25_2024/flight_11", "oct": "test_1/Oct_11_2024/flight_5"}
FOOT, TAIL = 0.3048, (1295, 1864)


def table(path):
    t = pd.read_csv(path, index_col=False, low_memory=False, encoding_errors="replace")
    return t.rename(columns=str.strip)


def load(name, mic=0):
    """(audio at 16 kHz, distance in metres per second, NaN where unknown, drone-free mask per second)."""
    d = ROOT / FLIGHTS[name]
    j = json.loads((d / "alignment_params.json").read_text())
    p = next(s for s in j.get("segments", [j]) if s.get("flight_csv"))
    wav = next(d.glob("*device_1_nosync*.wav"))
    with sf.SoundFile(wav) as f:                          # six channels of 32 bit: read in parts
        x = np.concatenate([resample_poly(b[:, mic], 1, 3) for b in f.blocks(48000 * 60, dtype="float32", always_2d=True)])
    n = len(x) // SR
    r = table(next((d.parent / "ref").glob("*.csv")))
    la, lo = (next(c for c in r.columns if k in c.lower()) for k in ("latitude", "longitude"))
    o = r[[la, lo]].apply(pd.to_numeric, errors="coerce").dropna()
    o = o[o[la].abs() > 1].median()
    t = table(d / p["flight_csv"])
    ms = t["time(millisecond)"].astype(float)
    t0 = ms.iloc[p["start_index_csv"]]
    t = t.assign(s=p["skip_seconds"] + (ms - t0) / 1000).drop_duplicates("s").sort_values("s")
    y, e = (t.latitude - o[la]) * 111132, (t.longitude - o[lo]) * 111320 * np.cos(np.radians(o[la]))
    h = t["height_above_takeoff(feet)"].astype(float) * FOOT
    mid = np.arange(n) + 0.5
    dist = np.interp(mid, t.s, np.sqrt(y ** 2 + e ** 2 + h ** 2), left=np.nan, right=np.nan)
    dist[np.interp(mid, t.s, h) < 1.5] = np.nan           # on the ground: neither drone nor drone-free
    free = mid < p["skip_seconds"] - 15
    if name == "mar2":
        free |= (mid >= TAIL[0]) & (mid < TAIL[1])
    return x[:n * SR].astype(np.float32), dist, free
