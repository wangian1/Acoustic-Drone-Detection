"""The limit of the current models at distance, and the one Berne test of the combined rule.

Rule: two-second models, alert if the mean of the last 2 OR the last 60 scores
is over its threshold (top or within 0.01 of top on both DDL drones in
combine_rules.py). Baseline: the live models with the 5-second mean. Both get
the same false-alarm budget on TAU. Fixed before looking at Berne: the rule
wins if time in alert at 50-150 m rises by at least 0.05 and at 0-50 m falls by
at most 0.03. Seconds below the live silence cutoff count as -6.2 in both.

RESULT: the rule "wins" on Berne (0.38 to 0.79), but not by hearing further. The
60-second average keeps an alert on from when the drone was closer: where it had
been far for a whole minute, both rules score 0.49. See combine_memory.py.
"""
import collections
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
import berne_test as b  # noqa: E402
import combine_rules as c  # noqa: E402
import combine_scores as s  # noqa: E402

from ml_project import data  # noqa: E402
from ml_project.live import QUIET, QUIET_LOGIT  # noqa: E402

RULES, SR = {"now": ("live", (5,)), "combined": ("two", (2, 60))}, data.SR


def pooled(m, ns, share, per_hour=np.inf):
    """DDL time in alert at 50-150 m and 100-150 m for a given false-alarm budget."""
    c.SHARE, c.PER_HOUR = share, per_hour
    r = c.Rule(ns, [c.mix(z[None], m) for z in c.C["tau"]])
    on, d = np.concatenate([r(c.mix(z[None], m)) for z, *_ in c.C["ddl"]]), np.concatenate([q[1] for q in c.C["ddl"]])
    fl = np.concatenate([r(c.mix(z[None], m)) for z in c.C["flip"]]).mean()
    return [float(on[(d >= lo) & (d < hi)].mean()) for lo, hi in ((0, 50), (50, 150), (100, 150))] + [float(fl)]


def berne_flight(parts):
    x, dist = [], []
    with zipfile.ZipFile(b.ZIP) as z:
        for _, _, wav, csv in parts:
            w, sr = sf.read(io.BytesIO(z.read(wav)), dtype="float32", always_2d=True)
            assert sr == 48000
            w = resample_poly(w[:, 0], 1, 3).astype(np.float32)[:30 * SR]
            g = pd.read_csv(io.BytesIO(z.read(csv)))
            r = np.hypot(g.X, g.Y)
            dist += [float(r[(g.time >= i) & (g.time < i + 1)].mean()) for i in range(len(w) // SR)]
            x.append(w[:len(w) // SR * SR])
    x = np.concatenate(x)
    z, quiet = s.score(x, None), np.array([x[i * SR:(i + 1) * SR].std() <= QUIET for i in range(len(x) // SR)])
    return {k: np.where(quiet, QUIET_LOGIT, v) for k, v in z.items()}, np.array(dist)


def main():
    out = {"cost": {}}
    for m, ns in (("live", (5,)), ("live", (2, 60)), ("two", (2, 60)), ("two", (2, 15))):
        for q in (0.0025, 0.005, 0.01, 0.02, 0.05, 0.1):
            v = pooled(m, ns, q, 3 if q == 0.0025 else np.inf)
            out["cost"][f"{m} {ns} {q}"] = v
            print(f"{m:5s}{str(ns):8s} false {q:.2%} of time: DDL 0-50 {v[0]:.2f}  50-150 {v[1]:.2f}  100-150 {v[2]:.2f} | flip field false {v[3]:.3f}", flush=True)
    c.SHARE, c.PER_HOUR = 0.0025, 3.0
    out["oracle two"] = c.oracle("two", [*c.BINS, (50, 150)])
    for k, v in out["oracle two"].items():
        print("two", k, "best single average, by seconds:", {n: round(q, 2) for n, q in v["oracle"].items()})

    fl = collections.defaultdict(list)
    for p in b.pieces():
        fl[p[0], p[1] // 1000].append(p)             # pieces of one part follow each other
    groups = []
    for v in fl.values():
        cut = np.flatnonzero(np.diff([p[1] for p in v]) != 1) + 1
        groups += [[v[i] for i in g] for g in np.split(np.arange(len(v)), cut)]
    got = Parallel(12)(delayed(berne_flight)(g) for g in groups)
    d, on = np.concatenate([q[1] for q in got]), {}
    for name, (m, ns) in RULES.items():
        r = c.Rule(ns, [c.mix(z[None], m) for z in c.C["tau"]])
        on[name] = np.concatenate([r(c.mix(z, m)) for z, _ in got])
        out["berne " + name] = {f"{lo}-{hi} m": float(on[name][(d >= lo) & (d < hi)].mean()) for lo, hi in ((0, 50), (50, 100), (100, 150), (150, 500), (50, 150))}
        print("Berne", name, {k: round(v, 3) for k, v in out["berne " + name].items()})
    who = np.concatenate([[g[0][0]] * len(q[1]) for g, q in zip(groups, got)])
    far, rng = (d >= 50) & (d < 150), np.random.default_rng(0)
    D = np.array([[(on["combined"][far & (who == f)].astype(float) - on["now"][far & (who == f)]).sum(), (far & (who == f)).sum()] for f in np.unique(who)])
    ci = np.percentile([(lambda q: q[0] / max(q[1], 1))(D[rng.integers(0, len(D), len(D))].sum(0)) for _ in range(5000)], [2.5, 97.5])
    n, o = out["berne combined"], out["berne now"]
    out["berne wins"] = bool(n["50-150 m"] >= o["50-150 m"] + 0.05 and n["0-50 m"] >= o["0-50 m"] - 0.03)
    print("change at 50-150 m, 95% by flight", ci.round(2), "WINS" if out["berne wins"] else "does not win", len(d), "s, groups", len(groups))
    out["berne change 95"] = ci.tolist()
    (data.ROOT / "results" / "combine_final.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
