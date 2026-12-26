"""DDL recordings (Zenodo 6459183, CC BY 4.0): real drones at 0-249 m.

A DJI Mini 2 and a Phantom 4 Pro, one microphone array, three sessions. The
files hold 0.1 s each and are numbered, so ten in a row make one second. The
name gives the distance. There is no drone-free audio. Only microphone 1 is
used. Empty and odd-sized files are skipped, and so is everything beyond
MAX_METRES: that is one recording of one drone, and may not be audible.

    uv run --no-sync python -m ml_project.ddl
"""
import io
import re
import zipfile

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import resample_poly

from . import data

ZIP = data.RAW / "ddl" / "MLSP_2022_Real_Data.zip"
NAME = re.compile(r"\d{14}(MINI|PRO4)(\d{3})(\d{3})(-\d\d|\d{3})\d{4}R(\d{6}-T\d+)-(\d+)\.wav")
SIZE, MAX_METRES = 307244, 150          # bytes of a complete 0.1 s file


def files():
    with zipfile.ZipFile(ZIP) as z:
        rows = [(*m.groups(), i.filename) for i in z.infolist()
                if i.file_size == SIZE and (m := NAME.fullmatch(i.filename.split("/")[-1]))]
    t = pd.DataFrame(rows, columns=["model", "bearing", "distance", "height", "session", "n", "file"])
    return t.astype({"bearing": int, "distance": int, "height": int, "n": int}).sort_values(["session", "n"], ignore_index=True)


def runs(t):
    """Unbroken stretches of at least a second."""
    new = (t.n.diff() != 1) | (t.session != t.session.shift())
    return [g for _, g in t.groupby(new.cumsum()) if len(g) >= 10]


def read(g):
    """(rows, clips, jump at the joins relative to ordinary sample steps)."""
    with zipfile.ZipFile(ZIP) as z:
        parts = [sf.read(io.BytesIO(z.read(f)), dtype="float32", always_2d=True)[0][:, 0].copy() for f in g.file]
    joins = np.array([abs(b[0] - a[-1]) for a, b in zip(parts, parts[1:])])
    steps = np.mean([np.abs(np.diff(p)).mean() for p in parts])
    x = resample_poly(np.concatenate(parts), 1, 6)
    rows, clips = [], []
    for k in range(len(g) // 10):
        q, w = g.iloc[k * 10:k * 10 + 10], x[k * data.SR:(k + 1) * data.SR]
        if w.std() < data.SILENCE_RMS or q.distance.mean() > MAX_METRES:
            continue
        clips.append(np.clip(np.round(w * 32767), -32768, 32767).astype(np.int16))
        rows.append(dict(source="ddl_" + q.model.iloc[0].lower(), recording=f"ddl:{q.session.iloc[0]}:{g.n.iloc[0]}", category="drone",
                         label=1, model=q.model.iloc[0], height=q.height.mean(), distance=q.distance.mean(), window=k, fold=-3))
    return rows, clips, float(joins.mean() / steps) if steps else 0.0


def build():
    got = Parallel(4)(delayed(read)(g) for g in runs(files()))
    t = pd.DataFrame([r for g in got for r in g[0]])
    data.save("ddl", t, np.stack([c for g in got for c in g[1]]))
    print("jump at joins / ordinary step, per stretch:", np.round(sorted(g[2] for g in got), 2))
    return t


if __name__ == "__main__":
    t = build()
    print(t.groupby(["source", pd.cut(t.distance, [-1, 25, 50, 100, 150])], observed=True).agg(
        seconds=("window", "size"), stretches=("recording", "nunique")).to_string())
