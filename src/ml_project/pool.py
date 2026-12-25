"""The combined dataset: ten independent drone sources plus backgrounds.

Every drone source has its own drone(s), microphone and place. Cross-validation
holds out whole sources, so a score always means "never heard this drone, this
microphone or this place".
"""
import io
import tarfile

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

from . import data
from .data import RAW, SR, load_audio

DREGON = RAW / "dregon"
FOLDS = [("dad", "leads"), ("zenodo", "nss"), ("salford", "kul"),
         ("idea", "cooee"), ("agh", "kumamoto")]
SOURCE_FOLD = {s: k for k, pair in enumerate(FOLDS) for s in pair}
MAX_DRONE = 600        # windows kept per drone source, so none dominates
CALIB_SHARE = 0.2      # background recordings reserved for thresholds
_BAND = butter(4, [500, 4000], "band", fs=SR, output="sos")


def seconds(x):
    return [w for _, w in data.windows(x)]


def flying(x, drop_db=12):
    """Windows within `drop_db` of the median level: skips drone-off sections."""
    w = seconds(x)
    lev = np.array([20 * np.log10(v.std() + 1e-9) for v in w])
    return [v for v, l in zip(w, lev) if l > np.median(lev) - drop_db]


def closest_second(x):
    """Time (s) of closest approach in a flyover, from 500-4000 Hz energy."""
    p = sosfilt(_BAND, x) ** 2
    k = SR // 2
    e = np.convolve(p, np.ones(k) / k, mode="same")
    return float(e.argmax() / SR)


def drone_items():
    """Yield (source, recording, [windows]) for every drone recording."""
    t, a = data.load("dad")
    for rec, idx in t[t.label == 1].groupby("session").groups.items():
        yield "dad", rec, [w for w in data.to_float(a[np.asarray(idx)])]
    for p in sorted((RAW / "salford").glob("Ed_*.wav")):
        if p.stem[-2:] not in ("M1", "M5", "M9"):
            continue
        x = load_audio(p)
        if "_F15_" in p.stem:            # flyover: only +-3 s around the pass
            c = int(closest_second(x) * SR)
            x = x[max(0, c - 3 * SR):c + 3 * SR]
        yield "salford", p.stem[:-3], seconds(x)
    layout = {
        "agh": "SPCUP19_AGH_data/ego-noise/mic array/*.wav",
        "idea": "SPCUP19_Idea!_ssu_data/*.wav",
        "kul": "SPCUP19_KU_Leuven_data/*.wav",
        "kumamoto": "SPCUP19_KumamoTech_data/*.wav",
        "leads": "SPCUP19_LEADS_UAV_data/data/*.wav",
        "nss": "SPCUP19_NSS_Chellamma_data/task_audio_edited.wav",
        "cooee": "SPCUP19_Shout_COOEE!_data/*.wav",
    }
    for source, pattern in layout.items():
        files = sorted(DREGON.glob(pattern))
        if not files:
            print(f"warning: no files for drone source '{source}'")
        for p in files:
            yield source, f"{source}:{p.stem}", flying(first_channel(p))
    for tar in sorted((RAW / "zenodo_fault").glob("drone_*.tar")):
        yield from zenodo_items(tar)


def first_channel(path):
    """One microphone, not an average: averaging an array acts as a beamformer."""
    import librosa
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return librosa.resample(x[:, 0], orig_sr=sr, target_sr=SR) if sr != SR else x[:, 0]


def zenodo_items(tar, n=400, seed=0):
    """A random sample of one drone's 0.5 s clips, mirrored to one second."""
    import soundfile as sf
    with tarfile.open(tar) as t:
        m = sorted((i for i in t.getmembers() if i.name.endswith(".wav") and "/mic1/" in i.name),
                   key=lambda i: i.name)
        pick = np.random.default_rng(seed).choice(len(m), n, replace=False)
        for i in sorted((m[k] for k in pick), key=lambda i: i.offset):
            x, sr = sf.read(io.BytesIO(t.extractfile(i).read()), dtype="float32")
            assert sr == SR
            # All three drones share the same campus noise, so one source.
            yield "zenodo", f"zenodo:{tar.stem}:{i.name.split('/')[-1][:-4]}", [np.r_[x, x[::-1]][:SR]]


def background_items():
    """Yield (source, recording, category, [windows])."""
    for path, _, _, session, _, cat in data.iter_esc():
        yield "esc50", session, cat, seconds(load_audio(path))
    t, a = data.load("dad")
    t0 = t[(t.label == 0) & (t.category != "esc50")]
    for (rec, cat), idx in t0.groupby(["session", "category"]).groups.items():
        yield "dad_misc", rec, cat, [w for w in data.to_float(a[np.asarray(idx)])]
    yield from tut_items()
    # Same microphones as two drone sources, motors off.
    for p in sorted((DREGON / "DREGON_clean_recordings_speech").glob("*.wav")):
        yield "dregon_off", "dregon_off", "speech, drone mic", seconds(first_channel(p))
    for p in sorted(DREGON.glob("SPCUP19_AGH_data/static clean/*.wav")):
        yield "agh_off", "agh_off", "white noise, drone mic", seconds(first_channel(p))


def tut_items(per_clip=4):
    base = RAW / "tut2017" / "TUT-acoustic-scenes-2017-evaluation"
    meta = base / "meta.txt"
    if not meta.exists():
        print("warning: TUT scenes not extracted")
        return
    for line in meta.read_text().splitlines():
        f, scene, *rest = line.split("\t")
        w = seconds(load_audio(base / f))
        yield "tut", f"tut:{rest[0] if rest else f}", scene, w[:: max(1, len(w) // per_clip)][:per_clip]


def build(seed=0):
    rng = np.random.default_rng(seed)
    rows, clips = [], []

    def add(source, rec, cat, label, ws):
        for k, w in enumerate(ws):
            if w.std() < data.SILENCE_RMS:
                continue
            clips.append(np.clip(np.round(w * 32767), -32768, 32767).astype(np.int16))
            rows.append(dict(source=source, recording=rec, category=cat, label=label, window=k))

    for s, r, ws in drone_items():
        add(s, r, "drone", 1, ws)
    for s, r, c, ws in background_items():
        add(s, r, c, 0, ws)
    t = pd.DataFrame(rows)
    keep = np.ones(len(t), bool)
    for s, idx in t[t.label == 1].groupby("source").groups.items():
        if len(idx) > MAX_DRONE:
            keep[rng.choice(np.asarray(idx), len(idx) - MAX_DRONE, replace=False)] = False

    # Folds: whole drone sources; whole background recordings.
    t["fold"] = t.source.map(SOURCE_FOLD)
    bg = np.array(sorted(t.recording[(t.label == 0) & ~t.source.isin(["agh_off", "dregon_off"])].unique()))
    bg = rng.permutation(bg)
    n_cal = int(CALIB_SHARE * len(bg))
    fold = {r: -1 for r in bg[:n_cal]} | {r: i % len(FOLDS) for i, r in enumerate(bg[n_cal:])}
    # ESC-50 clips that were mixed into DroneAudioDataset's drone files must
    # stay with those files, in every fold and never in calibration.
    fold |= {p: SOURCE_FOLD["dad"] for ps in data.links()[1].values() for p in ps}
    m = t.fold.isna()
    t.loc[m, "fold"] = t.recording[m].map(fold)
    t.loc[t.source == "agh_off", "fold"] = SOURCE_FOLD["agh"]   # same mics as AGH's drone
    t.loc[t.source == "dregon_off", "fold"] = -2                # external test only
    t["fold"] = t.fold.astype(int)                              # -1 = calibration
    t = t[keep].reset_index(drop=True)
    data.save("pool", t, np.stack(clips)[keep])
    return t


if __name__ == "__main__":
    t = build()
    print(t.groupby(["label", "source"]).agg(windows=("window", "size"), recordings=("recording", "nunique")))
    print(t.pivot_table(index="fold", columns="label", values="window", aggfunc="size"))
    for k in range(len(FOLDS)):
        assert not set(t.recording[t.fold == k]) & set(t.recording[t.fold != k])
