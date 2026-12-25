"""False alarms at the live settings on TAU Mobile, by recording device and scene.

Uses the scores cached by scripts/average_small.py. The recordings were never
used to train or calibrate these models. Each 10 s clip counts on its own, so
one long false alert spanning several clips would be counted more than once.
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402

from ml_project import data  # noqa: E402
from ml_project.metrics import calibrate_threshold  # noqa: E402


def main():
    t, audio = data.load("pool")
    cal = np.asarray(audio)[t.fold.to_numpy() == -1]
    bg = np.load(a.CACHE / "tau_seconds.npy").reshape(-1, len(a.FOLDS), len(a.SEEDS), 10)
    names = []
    for p in sorted((data.RAW / "tau_mobile").glob("*.audio.*.zip")):
        with zipfile.ZipFile(p) as z:
            names += [n.split("/")[-1][:-4] for n in z.namelist() if n.endswith(".wav")]
    names = [names[i] for i in np.random.default_rng(0).permutation(len(names))[:a.N_TAU]]
    device, scene = (np.array([n.split("-")[i] for n in names]) for i in (-1, 0))
    zc = np.array([[a.onnx_scores(a.folder(k, s), "model_int8.onnx", cal) for s in a.SEEDS] for k in a.FOLDS])
    out = {}
    for label, groups in (("one copy", [[0], [1], [2]]), ("average of 3", [[0, 1, 2]])):
        hit, rate = [], []
        for k in a.FOLDS:
            for g in groups:
                thr = calibrate_threshold(zc[k][g].mean(0), 0.01)
                z = bg[:, k][:, g].mean(1)
                hit.append(z >= thr)
                rate.append(a.alerts_per_hour(a.rolling(z, "3 of 5"), thr))
        m = np.mean(hit, 0)
        out[label] = {"windows_flagged": float(m.mean()), "alerts_per_hour_3of5": float(np.mean(rate)),
                      "by_device": {d: float(m[device == d].mean()) for d in np.unique(device).tolist()},
                      "by_scene": {d: float(m[scene == d].mean()) for d in np.unique(scene).tolist()}}
        print(label, json.dumps(out[label], indent=1))
    (data.ROOT / "results" / "street_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
