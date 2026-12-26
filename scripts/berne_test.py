"""The live model on Fraunhofer's Berne flights (GPS distances, never trained on).

Zenodo 17525811, CC BY 4.0: 30-second pieces of 8 flights, 8 microphones.
Only microphone 1 is used. Nothing is tuned here. Three measures by distance:

  live alert   mean of 5 seconds against the live threshold, as in config/detector_v3.json (the default until 2026-12-26)
  1% reserved  single seconds, threshold at 1% false alarms on the reserved clips
  1% traffic   single seconds, threshold at 1% false alarms on IDMT-Traffic

Caveats: distances are horizontal (GPS, equal altitude assumed), the set has no
labelled drone-free audio, and its Phantom 4 may resemble drones we trained on.
Every second counts as "drone", also if a motor happened to be off. The live
program skips nearly silent seconds; this test does not (see quiet_check.py).
"""
import collections
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from ml_project import data  # noqa: E402
from ml_project.deploy import load_config, load_detector  # noqa: E402
from ml_project.metrics import calibrate_threshold  # noqa: E402
from ml_project.pool import first_channel  # noqa: E402

SR = data.SR
ZIP = data.RAW / "berne" / "MicArrayData30s.zip"
CFG = load_config(data.ROOT / "config" / "detector_v3.json")
BINS = [0, 25, 50, 75, 100, 150, 200, 500]
M = CFG["average_seconds"]


def pieces():
    """[(flight, piece number, wav name, csv name)] in time order."""
    by = collections.defaultdict(dict)
    with zipfile.ZipFile(ZIP) as z:
        for n in z.namelist():
            if "__MACOSX" not in n and n.endswith((".wav", ".csv")):
                by[n.rsplit("/", 1)[0]][n[-3:]] = n
    out = []
    for d, f in by.items():
        flight, part, k = re.fullmatch(r"(.+)_(\d+)_(\d+)", d.split("/")[-1]).groups()
        flight = re.sub(r"_+", " ", flight.split("records_")[-1]) + " " + flight[11:16]
        out.append((flight, int(part) * 1000 + int(k), f["wav"], f["csv"]))
    return sorted(out)


def score_piece(items):
    import librosa
    det, rows = load_detector(CFG, data.ROOT), []
    with zipfile.ZipFile(ZIP) as z:
        for flight, k, wav, csv in items:
            x, sr = sf.read(io.BytesIO(z.read(wav)), dtype="float32", always_2d=True)
            x = librosa.resample(x[:, 0], orig_sr=sr, target_sr=SR)
            g = pd.read_csv(io.BytesIO(z.read(csv)))
            g["d"] = np.hypot(g.X, g.Y)
            for s in range(len(x) // SR):
                c = x[s * SR:(s + 1) * SR]
                near = g.d[(g.time >= s) & (g.time < s + 1)]
                rows.append((flight, k, s, float(near.mean()) if len(near) else np.nan,
                             det.logit(c), 20 * np.log10(c.std() + 1e-9)))
    return rows


def score_wavs(paths):
    det, out = load_detector(CFG, data.ROOT), []
    for p in paths:
        x = first_channel(p)
        out += [det.logit(x[i:i + SR]) for i in range(0, len(x) - SR + 1, SR)]
    return out


def score_clips(clips):
    det = load_detector(CFG, data.ROOT)
    return [det.logit(c / 32768) for c in clips]


def spread(f, items, n=24):
    return sum(Parallel(data.WORKERS)(delayed(f)([items[i] for i in q]) for q in np.array_split(np.arange(len(items)), n)), [])


def main():
    t = pd.DataFrame(spread(score_piece, pieces()), columns=["flight", "piece", "second", "distance", "logit", "level"])
    t.to_csv(data.PROCESSED / "berne_scores.csv", index=False)
    print(f"{len(t)} seconds, {t.distance.isna().sum()} without a position")
    pool, audio = data.load("pool")
    reserved = spread(score_clips, list(np.asarray(audio)[(pool.fold == -1).to_numpy()]))
    traffic = spread(score_wavs, sorted((data.RAW / "idmt_traffic" / "IDMT_Traffic" / "audio").glob("*.wav")))
    live = CFG["threshold_logit"]
    thr = {"1% reserved": calibrate_threshold(reserved, 0.01), "1% traffic": calibrate_threshold(traffic, 0.01)}
    # The first M-1 seconds of each piece have no full history and are left out.
    t["mean"] = t.groupby(["flight", "piece"]).logit.transform(lambda v: v.rolling(M).mean())
    t["live alert"] = np.where(t["mean"].isna(), np.nan, t["mean"] >= live)
    for k, v in thr.items():
        t[k] = (t.logit >= v).astype(float)
    t = t.dropna(subset=["distance"])
    t["bin"] = pd.cut(t.distance, BINS, right=False, labels=[f"{a}-{b} m" for a, b in zip(BINS, BINS[1:])])
    cols = ["live alert", *thr]
    print("thresholds: live", round(live, 2), {k: round(v, 2) for k, v in thr.items()})
    tab = t.groupby("bin", observed=True)[cols].mean().assign(seconds=t.groupby("bin", observed=True).size(),
                                                               flights=t.groupby("bin", observed=True).flight.nunique())
    print(tab.round(3).to_string())
    fl = t.groupby("flight")[cols].mean().assign(seconds=t.groupby("flight").size())
    print(fl.round(3).to_string())
    cross = {c: t.pivot_table(index="flight", columns="bin", values=c, observed=True) for c in cols}
    print("live alert by flight and distance\n" + cross["live alert"].round(2).to_string())
    out = {"thresholds": {"live": live, **thr}, "all": t[cols].mean().to_dict(), "by_distance": tab.to_dict("index"),
           "by_flight": fl.to_dict("index"),
           "by_flight_and_distance": {c: {f: {b: v for b, v in r.items() if v == v} for f, r in x.to_dict("index").items()}
                                      for c, x in cross.items()}}
    (data.ROOT / "results" / "berne_test.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
