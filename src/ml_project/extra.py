"""Extra training recordings, kept apart from the ten-source test pool.

Polish outdoor set: 17 drones, one recorder, four places (one source each).
DJI Flip set: one drone at 5-70 m, plus background from the same microphones.
Saved as its own dataset so the pool, its folds and its tests stay unchanged.

    uv run python -m ml_project.extra
"""
import io
import re
import zipfile

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from . import data
from .data import RAW, SR

PLACE = {**{d: "kielce" for d in (1, 2)}, **{d: "gdansk" for d in (3, 4, 5, 6)},
         **{d: "debogorze" for d in range(7, 14)}, **{d: "lapalice" for d in (14, 15, 16, 17)}}
NAME = re.compile(r"x[46]_d(\d+)_([a-z0-9]+)_(\d+)m_(\d+)m_\d+_\d+\.wav", re.I)
# Models that also appear in the Salford test recordings.
IN_SALFORD = ("matrice300", "yuneech520", "yuneech520ertk")
FLIP = "UAV_Acoustic_Dataset_v1.1.0_Data_and_Experiments_compressed.zip"


def parse(name):
    """(drone number, model, height, distance), or None for speech and other files."""
    m = NAME.fullmatch(name.split("/")[-1])
    return (int(m[1]), m[2].lower(), int(m[3]), int(m[4])) if m else None


def pick(z, name, n):
    """`n` one-second windows spread over a recording, skipping its ends."""
    x, sr = sf.read(io.BytesIO(z.read(name)), dtype="float32", always_2d=True)
    x = librosa.resample(x[:, 0], orig_sr=sr, target_sr=SR)
    starts = np.linspace(min(SR, len(x) // 10), len(x) - 2 * SR, n).astype(int)
    return [x[i:i + SR] for i in np.unique(starts[starts >= 0])]


def items():
    for p in sorted((RAW / "polish_uav").glob("*.zip")):
        with zipfile.ZipFile(p) as z:
            for name in sorted(z.namelist()):
                if (q := parse(name)) is None:
                    continue
                d, model, h, dist = q
                yield dict(source="polish_" + PLACE[d], recording="polish:" + name.split("/")[-1][:-4],
                           category="drone", label=1, model=model, height=h, distance=dist), pick(z, name, 3)
    with zipfile.ZipFile(RAW / "dji_flip" / FLIP) as z:
        r = pd.read_csv(io.BytesIO(z.read("dataset/metadata/recordings.csv"))).set_index("recording_id")
        f = pd.read_csv(io.BytesIO(z.read("dataset/metadata/files.csv")))
        for rec, path in f[f.channel_index == 0].set_index("recording_id").relative_path.items():
            uav = "real_uav" in path
            kind = "drone" if uav else "field, flip mic" if "real_background" in path else "replay, flip mic"
            yield dict(source="flip" if uav else "flip_bg", recording="flip:" + rec, category=kind, label=int(uav),
                       model="flip" if uav else "", height=r.height_m[rec], distance=r.horizontal_distance_m[rec]), \
                pick(z, "dataset/" + path, 6 if uav else 40 if "field" in kind else 10)


def build():
    rows, clips = [], []
    for info, ws in items():
        for k, w in enumerate(ws):
            if w.std() >= data.SILENCE_RMS:
                clips.append(np.clip(np.round(w * 32767), -32768, 32767).astype(np.int16))
                rows.append({**info, "window": k, "fold": -3})
    t = pd.DataFrame(rows)
    data.save("extra", t, np.stack(clips))
    return t


if __name__ == "__main__":
    t = build()
    print(t.groupby(["label", "source", "category", "model"]).agg(
        windows=("window", "size"), recordings=("recording", "nunique")).to_string())
