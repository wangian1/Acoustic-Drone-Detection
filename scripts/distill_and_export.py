"""Distil AST into the small CNN, quantize to INT8, measure, and ship.

1. Per fold: teacher, plain CNN, distilled student, and its ONNX float/INT8
   versions, all scored on the held-out sources.
2. Final model: teacher and student trained on all folds, exported to
   models/drone_cnn, with the threshold set on calibration background only.

Run scripts/run_ladder.py first: it saves the teachers.
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from run_ladder import per_source, source_weights  # noqa: E402

from ml_project import data  # noqa: E402
from ml_project.augment import ALL  # noqa: E402
from ml_project.deploy import OnnxDetector, export  # noqa: E402
from ml_project.metrics import calibrate_threshold  # noqa: E402
from ml_project.models import ASTDetector, CNNDetector, predict, train  # noqa: E402
from ml_project.pool import FOLDS  # noqa: E402

TARGET_FA = 0.01


def onnx_scores(folder, name, clips):
    d = OnnxDetector(folder, name)
    return np.array([d.logit(c / 32768) for c in clips])


def main():
    t, audio = data.load("pool")
    audio = np.asarray(audio)
    y, fold = t.label.to_numpy(), t.fold.to_numpy()
    cal = np.flatnonzero(fold == -1)
    rng = np.random.default_rng(0)
    names = ["Teacher (AST + all)", "CNN + all", "Student, PyTorch", "Student, ONNX float32", "Student, ONNX INT8"]
    res = {n: {} for n in names}

    def student(tr, teacher):
        return train(CNNDetector(), audio[tr], y[tr], ALL, epochs=12, lr=2e-3,
                     weights=source_weights(t.iloc[tr]), teacher=teacher)

    def quant_clips(tr):     # training audio only; half drone, half background
        return audio[np.r_[rng.choice(tr[y[tr] == 1], 100), rng.choice(tr[y[tr] == 0], 100)]]

    for k in range(len(FOLDS)):
        tr, te = np.flatnonzero((fold >= 0) & (fold != k)), np.flatnonzero(fold == k)
        idx = np.r_[te, cal]
        teacher = ASTDetector()
        teacher.load_state_dict(torch.load(data.PROCESSED / f"teacher_fold{k}.pt"))
        teacher.cuda()
        s = student(tr, teacher)
        torch.save(s.state_dict(), data.PROCESSED / f"student_fold{k}.pt")
        plain = train(CNNDetector(), audio[tr], y[tr], ALL, epochs=12, lr=2e-3, weights=source_weights(t.iloc[tr]))
        got = {names[0]: predict(teacher, audio[idx]), names[1]: predict(plain, audio[idx]),
               names[2]: predict(s, audio[idx])}
        tmp = data.PROCESSED / f"export_fold{k}"
        export(s, tmp, quant_clips(tr))
        got[names[3]] = onnx_scores(tmp, "model.onnx", audio[idx])
        got[names[4]] = onnx_scores(tmp, "model_int8.onnx", audio[idx])
        for n, v in got.items():
            full = np.full(len(t), np.nan)
            full[idx] = v
            res[n].update(per_source(t, full, te, cal))
        print(f"fold {k} done", flush=True)

    out = {n: {"summary": {k: [float(f([v[k] for v in r.values()])) for f in (np.mean, np.min, np.max)]
                           for k in next(iter(r.values()))}, "sources": r} for n, r in res.items()}

    tr = np.flatnonzero(fold >= 0)
    teacher = train(ASTDetector(), audio[tr], y[tr], ALL, epochs=3, lr=3e-5, batch=32,
                    weights=source_weights(t.iloc[tr]))
    final = student(tr, teacher)
    folder = data.ROOT / "models" / "drone_cnn"
    torch.save(teacher.state_dict(), data.PROCESSED / "teacher_final.pt")
    torch.save(final.state_dict(), folder.parent / "drone_cnn.pt")
    export(final, folder, quant_clips(tr))
    size = {"Teacher (AST + all)": sum(p.numel() * 4 for p in teacher.parameters())}
    for n, f in ((names[3], "model.onnx"), (names[4], "model_int8.onnx")):
        d = OnnxDetector(folder, f)
        fe, net = d.timing()
        out[n] |= {"kb": (folder / f).stat().st_size / 1024, "front_ms": fe, "net_ms": net}
    out[names[0]]["kb"] = size[names[0]] / 1024
    # Ship the faster of the two; both have been scored above.
    ship = "model_int8.onnx" if out[names[4]]["net_ms"] <= out[names[3]]["net_ms"] else "model.onnx"
    cfg = {"model_dir": "models/drone_cnn", "model": ship, "hop_seconds": 1.0, "k": 3, "n": 5,
           "target_fa": TARGET_FA,
           "threshold_logit": calibrate_threshold(onnx_scores(folder, ship, audio[cal]), TARGET_FA),
           "calibrated_on": f"{len(cal)} reserved background clips, {dt.date.today()}"}
    (data.ROOT / "config" / "detector.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (data.ROOT / "results" / "deployment.json").write_text(json.dumps(out, indent=2))
    for n, r in out.items():
        q = r["summary"]
        print(f"{n:24s} AUC {q['auc'][0]:.3f} Pd1 {q['pd1'][0]:.3f} Pd5 {q['pd5'][0]:.3f} "
              f"frozen Pd {q['cal_pd1%'][0]:.3f} FPR {q['cal_fpr1%'][0]:.3f} "
              + " ".join(f"{k} {r[k]:.2f}" for k in ("kb", "front_ms", "net_ms") if k in r))
    print(cfg)


if __name__ == "__main__":
    main()
