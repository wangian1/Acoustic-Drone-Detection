"""What fools the detector, and how often would it cry wolf?

Uses the INT8 student. Three tests, none on audio the scoring model saw:
1. False-alarm rate by sound type, on each fold's held-out background.
2. Continuous scenes: TUT segments stitched back into recordings, scored once
   a second, with and without the k-of-n rule -> false alerts per hour. The
   same rule is applied to held-out continuous drone recordings.
3. New dataset: the shipped model at its shipped threshold on IDMT-Traffic
   and on speech recorded by a drone's own microphones with motors off.
"""
import collections
import json
import re
import sys

import numpy as np
from joblib import Parallel, delayed

from ml_project import data, pool
from ml_project.deploy import OnnxDetector, load_config
from ml_project.metrics import calibrate_threshold

VEHICLE = {"C": "car", "T": "truck", "M": "motorcycle", "B": "bus"}


def score_files(folder, name, paths):
    """Mean of the per-second fire decisions needs raw logits per file."""
    d = OnnxDetector(folder, name)
    out = []
    for p in paths:
        x = pool.first_channel(p)
        out.append([d.logit(x[i:i + data.SR]) for i in range(0, len(x) - data.SR + 1, data.SR)])
    return out


def smooth(fired, k, n):
    c = np.cumsum(np.r_[0, fired])
    i = np.arange(1, len(c))
    return (c[i] - c[np.maximum(0, i - n)]) >= k


def rising(a):
    return int((np.diff(np.r_[0, a.astype(int)]) == 1).sum())


TAG = sys.argv[1] if len(sys.argv) > 1 else ""      # "_v2" tests the improved small model


def main():
    cfg = load_config(data.ROOT / "config" / f"detector{TAG}.json")
    t, audio = data.load("pool")
    fold, y = t.fold.to_numpy(), t.label.to_numpy()
    cal = np.flatnonzero(fold == -1)
    dets, thr, thr5 = {}, {}, {}
    z = np.full(len(t), np.nan)
    for f in range(len(pool.FOLDS)):
        d = dets[f] = OnnxDetector(data.PROCESSED / f"export{TAG}_fold{f}", "model_int8.onnx")
        c = [d.logit(a / 32768) for a in audio[cal]]
        thr[f], thr5[f] = calibrate_threshold(c, 0.01), calibrate_threshold(c, 0.05)
        for i in np.flatnonzero(fold == f):
            z[i] = d.logit(audio[i] / 32768)
    out = {}

    # 1. by sound type
    m = (y == 0) & (fold >= 0)
    fire = np.array([z[i] >= thr[fold[i]] if m[i] else False for i in range(len(t))])
    g = t[m].assign(fired=fire[m]).groupby(["source", "category"])
    tab = g.agg(windows=("fired", "size"), recordings=("recording", "nunique"), rate=("fired", "mean")).reset_index()
    out["by_type"] = tab.sort_values("rate", ascending=False).to_dict("records")
    print(f"held-out background overall: {fire[m].mean():.3%} of {m.sum()} windows")
    print(tab.sort_values("rate", ascending=False).head(15).to_string(index=False))

    # 2. continuous scenes and drones
    base = data.RAW / "tut2017" / "TUT-acoustic-scenes-2017-evaluation"
    rec_fold = dict(zip(t.recording, t.fold))
    segs = collections.defaultdict(list)
    for line in (base / "evaluation_setup" / "map.txt").read_text().splitlines():
        a, b = line.split("\t")
        q = re.fullmatch(r"audio/(\w+?)_(\d+)_(\d+)\.wav", a)
        q = q or re.fullmatch(r"audio/(\w+?)_(\d+)_(\d+)\.wav", b)
        f = b if "_" in a else a
        segs[q[1]].append((int(q[2]), base / f))
    rec_of = {l.split("\t")[0]: l.split("\t")[2] for l in (base / "meta.txt").read_text().splitlines()}
    runs = []
    for parts in segs.values():
        parts.sort()
        rec = rec_of[str(parts[0][1].relative_to(base))]
        f = rec_fold.get(f"tut:{rec}", -1)
        if f < 0:
            continue
        cur, last = [], None
        for s, p in parts:                       # only join segments that touch
            if last is not None and s != last + 10:
                runs.append((f, np.concatenate(cur)))
                cur = []
            cur.append(data.load_audio(p))
            last = s
        runs.append((f, np.concatenate(cur)))

    def fires(f, x, th):
        return np.array([dets[f].logit(x[i:i + data.SR]) >= th
                         for i in range(0, len(x) - data.SR + 1, data.SR)])
    drones = {}
    for s, pat in (("idea", "SPCUP19_Idea*/*.wav"), ("nss", "SPCUP19_NSS*/task_audio_edited.wav"),
                   ("agh", "SPCUP19_AGH_data/ego-noise/mic array/*.wav"), ("kul", "SPCUP19_KU*/*.wav"),
                   ("kumamoto", "SPCUP19_Kum*/data1.wav"), ("leads", "SPCUP19_LEADS*/data/*.wav"),
                   ("cooee", "SPCUP19_Shout*/*.wav")):
        drones[s] = [pool.first_channel(p) for p in sorted(pool.DREGON.glob(pat))]
    out["streaming"] = []
    for label, th in (("1%", thr), ("5%", thr5)):
        bg = [fires(f, x, th[f]) for f, x in runs]
        dr = {s: [fires(pool.SOURCE_FOLD[s], x, th[pool.SOURCE_FOLD[s]]) for x in xs] for s, xs in drones.items()}
        hours = sum(map(len, bg)) / 3600
        for k, n in ((1, 1), (2, 3), (3, 5), (4, 5)):
            alerts = sum(rising(smooth(b, k, n)) for b in bg)
            # Skip the first n seconds: the rule cannot be satisfied sooner.
            pd = {s: float(np.mean(np.concatenate([smooth(b, k, n)[n - 1:] for b in v]))) for s, v in dr.items()}
            r = dict(target=label, k=k, n=n, hours=hours, alerts=alerts, alerts_per_hour=alerts / hours,
                     time_in_alert=float(np.concatenate([smooth(b, k, n) for b in bg]).mean()),
                     pd_mean=float(np.mean(list(pd.values()))), pd=pd)
            out["streaming"].append(r)
            print(f"target {label} rule {k}/{n}: {alerts} false alerts in {hours:.2f} h = {r['alerts_per_hour']:.1f}/h, "
                  f"drone time in alert {r['pd_mean']:.2f}")

    # 3. IDMT-Traffic, never used for training or calibration
    files = sorted((data.RAW / "idmt_traffic" / "IDMT_Traffic" / "audio").glob("*.wav"))
    folder = data.ROOT / cfg["model_dir"]
    parts = [files[i::20] for i in range(20)]
    got = Parallel(data.WORKERS)(delayed(score_files)(folder, cfg["model"], p) for p in parts)
    rate = collections.defaultdict(list)
    for ps, zs in zip(parts, got):
        for p, zz in zip(ps, zs):
            n = p.stem.split("_")
            kind = "empty road" if n[-1].endswith("BG") else VEHICLE[n[6][0]]
            hits = [v >= cfg["threshold_logit"] for v in zz]
            rate[kind] += hits
            rate["site: " + n[1]] += hits
            rate["mic: " + ("SE" if "SE" in n else "ME")] += hits
            rate["all traffic"] += hits
    sp = [w for p in (pool.DREGON / "DREGON_clean_recordings_speech").glob("*.wav") for w in pool.seconds(pool.first_channel(p))]
    d = OnnxDetector(folder, cfg["model"])
    rate["speech on drone mic, motors off"] = [d.logit(w) >= cfg["threshold_logit"] for w in sp]
    out["external"] = {k: dict(windows=len(v), rate=float(np.mean(v))) for k, v in rate.items()}
    for k, v in sorted(out["external"].items(), key=lambda q: -q[1]["rate"]):
        print(f"{k:36s} {v['rate']:.2%} of {v['windows']}")
    (data.ROOT / "results" / f"false_alarms{TAG}.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
