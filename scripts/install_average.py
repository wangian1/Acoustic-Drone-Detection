"""Install the average of three small models with the 5-second mean rule.

Copy 0 is models/drone_cnn_v2 from scripts/improve_small.py; copies 1 and 2
are trained the same way with other seeds. The threshold gives 3 false alerts
per hour on the TAU Mobile recordings, which none of these models trained on.
Before that, the same recipe is checked on held-out folds: the threshold is
set on TAU and the false alerts are counted on held-out TUT scenes.
"""
import collections
import datetime as dt
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402

from ml_project import data  # noqa: E402
from ml_project.augment import ALL  # noqa: E402
from ml_project.deploy import OnnxDetector, export  # noqa: E402
from ml_project.metrics import calibrate_threshold  # noqa: E402
from ml_project.models import YamnetDetector, train  # noqa: E402

RULE, TARGET = "mean of 5", 3
DIRS = ["models/drone_cnn_v2", "models/drone_cnn_v2_s1", "models/drone_cnn_v2_s2"]


def train_finals(t, audio):
    te, ta = data.load("extra")
    tr = np.flatnonzero(t.fold.to_numpy() >= 0)
    tt, x = pd.concat([t.iloc[tr], te], ignore_index=True), np.concatenate([audio[tr], np.asarray(ta)])
    y = tt.label.to_numpy()
    for s in (1, 2):
        out = data.ROOT / DIRS[s]
        if (out / "model.pt").exists():
            continue
        teacher = a.Teachers([a.CACHE / f"final_teacher_s{q}.pt" for q in range(3)])
        m = train(YamnetDetector(), x, y, ALL, epochs=a.PICK.epochs, lr=a.PICK.lr, seed=s,
                  weights=a.source_weights(tt), teacher=teacher)
        rng = np.random.default_rng(0)
        export(m, out, x[np.r_[rng.choice(np.flatnonzero(y == 1), 100), rng.choice(np.flatnonzero(y == 0), 100)]])
        torch.save(m.state_dict(), out / "model.pt")
        print("trained final copy", s, flush=True)


def tut_runs(t):
    """(fold, audio) for held-out TUT recordings, touching segments joined."""
    base = data.RAW / "tut2017" / "TUT-acoustic-scenes-2017-evaluation"
    fold, segs = dict(zip(t.recording, t.fold)), collections.defaultdict(list)
    for line in (base / "evaluation_setup" / "map.txt").read_text().splitlines():
        x, y = line.split("\t")
        q = re.fullmatch(r"audio/(\w+?)_(\d+)_(\d+)\.wav", x) or re.fullmatch(r"audio/(\w+?)_(\d+)_(\d+)\.wav", y)
        segs[q[1]].append((int(q[2]), base / (y if "_" in x else x)))
    rec = {l.split("\t")[0]: l.split("\t")[2] for l in (base / "meta.txt").read_text().splitlines()}
    for parts in segs.values():
        parts.sort()
        f = fold.get(f"tut:{rec[str(parts[0][1].relative_to(base))]}", -1)
        if f < 0:
            continue
        cur, last = [], None
        for s, p in parts:
            if last is not None and s != last + 10:
                yield f, np.concatenate(cur)
                cur = []
            cur.append(data.load_audio(p))
            last = s
        yield f, np.concatenate(cur)


def check_transfer(t, audio):
    """False alerts per hour on TUT: old live setup against the new one."""
    bg = np.load(a.CACHE / "tau_seconds.npy").reshape(-1, len(a.FOLDS), len(a.SEEDS), 10)
    cal = np.asarray(audio)[t.fold.to_numpy() == -1]
    res = collections.defaultdict(lambda: [0, 0.0])
    dets = {k: [OnnxDetector(a.folder(k, s)) for s in a.SEEDS] for k in a.FOLDS}
    new = {k: a.threshold(a.rolling(bg[:, k].mean(1), RULE), TARGET) for k in a.FOLDS}
    old = {k: calibrate_threshold(a.onnx_scores(a.folder(k, 0), "model_int8.onnx", cal), 0.01) for k in a.FOLDS}
    for k, x in tut_runs(t):
        z = a.logits(dets[k], x)
        if z.shape[1] <= a.WARM:
            continue
        for name, r, thr in (("old", a.rolling(z[:1], "3 of 5"), old[k]), ("new", a.rolling(z.mean(0)[None], RULE), new[k])):
            res[name][0] += a.alerts_per_hour(r, thr) * r.size / 3600
            res[name][1] += r.size / 3600
    out = {n: {"alerts": round(c), "hours": h, "per_hour": c / h} for n, (c, h) in res.items()}
    print("held-out TUT scenes:", out, flush=True)
    return out


def final_scores(names):
    dets, zips, out = [OnnxDetector(data.ROOT / d) for d in DIRS], {}, []
    import io

    import librosa
    import soundfile as sf
    for p, n in names:
        z = zips.setdefault(p, zipfile.ZipFile(p))
        x, sr = sf.read(io.BytesIO(z.read(n)), dtype="float32", always_2d=True)
        out.append(a.logits(dets, librosa.resample(x[:, 0], orig_sr=sr, target_sr=data.SR))[:, :10])
    return np.stack(out)


def main():
    t, audio = data.load("pool")
    audio = np.asarray(audio)
    out = {"tut": check_transfer(t, audio)}
    train_finals(t, audio)
    names = []
    for p in sorted((data.RAW / "tau_mobile").glob("*.audio.*.zip")):
        with zipfile.ZipFile(p) as z:
            names += [(p, n) for n in z.namelist() if n.endswith(".wav")]
    names = [names[i] for i in np.random.default_rng(0).permutation(len(names))[:a.N_TAU]]
    z = np.concatenate(Parallel(data.WORKERS)(delayed(final_scores)([names[i] for i in q])
                                    for q in np.array_split(np.arange(len(names)), 60)))
    r = a.rolling(z.mean(1), RULE)
    thr = a.threshold(r, TARGET)
    share = float((r >= thr).mean())
    live = data.ROOT / "config" / "detector.json"
    cfg = {"model_dirs": DIRS, "model": "model_int8.onnx", "hop_seconds": 1.0, "average_seconds": 5,
           "target_fa": round(share, 5), "threshold_logit": thr,
           "threshold_for_alerts_per_hour": {str(n): round(a.threshold(r, n), 4) for n in (1, 3, 5, 10, 15)},
           "calibrated_on": f"{len(names)} TAU Mobile clips, {TARGET} false alerts per hour, {dt.date.today()}"}
    live.with_name("detector_v3.json").write_text(json.dumps(cfg, indent=2) + "\n")
    shutil.copy(live.with_name("detector_v3.json"), live)       # the previous one is detector_v2.json
    out["final"] = {"threshold": thr, "share_of_time_in_alert": share, "alerts_per_hour": a.alerts_per_hour(r, thr)}
    print(json.dumps(cfg, indent=1), out["final"])
    (data.ROOT / "results" / "install_average.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
