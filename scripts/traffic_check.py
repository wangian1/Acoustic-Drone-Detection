"""Old and new small models at the same traffic false-alarm rate.

The final models were trained on every drone source, so this uses the fold
models. Each is run on IDMT-Traffic (all of it, one-second windows) and on its
hidden drone sources. Run after seeing that the new model false-alarms more on
traffic; it explains that result and was not used to choose or tune anything.
"""
import json

import numpy as np
from joblib import Parallel, delayed

from ml_project import data, pool
from ml_project.deploy import OnnxDetector
from ml_project.metrics import calibrate_threshold

RATES = (0.005, 0.01, 0.02, 0.05)


def scores(folder, paths):
    d, out = OnnxDetector(folder, "model_int8.onnx"), []
    for p in paths:
        x = pool.first_channel(p)
        out += [d.logit(x[i:i + data.SR]) for i in range(0, len(x) - data.SR + 1, data.SR)]
    return out


def main():
    t, audio = data.load("pool")
    fold, y = t.fold.to_numpy(), t.label.to_numpy()
    cal = np.flatnonzero(fold == -1)
    files = sorted((data.RAW / "idmt_traffic" / "IDMT_Traffic" / "audio").glob("*.wav"))
    out = {}
    for name, tag in (("old", ""), ("new", "_v2")):
        traffic, pd = {}, {}
        for f in range(5):
            folder = data.PROCESSED / f"export{tag}_fold{f}"
            z = np.concatenate(Parallel(data.WORKERS)(delayed(scores)(folder, files[i::20]) for i in range(20)))
            d = OnnxDetector(folder, "model_int8.onnx")
            frozen = calibrate_threshold([d.logit(a / 32768) for a in audio[cal]], 0.01)
            traffic[f] = float(np.mean(z >= frozen))
            for s in t.source[(fold == f) & (y == 1)].unique():
                q = np.array([d.logit(a / 32768) for a in audio[(fold == f) & (y == 1) & (t.source == s).to_numpy()]])
                pd[s] = {"frozen": float(np.mean(q >= frozen)),
                         **{str(r): float(np.mean(q > np.quantile(z, 1 - r))) for r in RATES}}
        out[name] = {"traffic_rate_at_frozen": traffic, "pd": pd,
                     "mean_pd": {k: float(np.mean([v[k] for v in pd.values()])) for k in pd["dad"]}}
        print(name, "traffic false alarms per fold:", {k: round(v, 4) for k, v in traffic.items()},
              "\n   drones caught when traffic false alarms are held at:",
              {k: round(v, 3) for k, v in out[name]["mean_pd"].items()}, flush=True)
    (data.ROOT / "results" / "traffic_check.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
