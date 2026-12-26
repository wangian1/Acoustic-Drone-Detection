"""Does the 60-second average hear far drones, or remember near ones?

Only seconds are counted where the drone stayed beyond a given distance for the
whole last minute (or since the recording began). The time an alert stays on
after the drone's sound has gone is measured too: drone seconds are followed by
TAU background. Same rules and budget as scripts/combine_final.py; nothing is chosen here.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import berne_test as b  # noqa: E402
import combine_final as f  # noqa: E402
import combine_rules as c  # noqa: E402

from ml_project import data  # noqa: E402


def least(d, n=60):
    """Smallest distance in the last n seconds."""
    return np.array([np.nanmin(d[max(0, i - n + 1):i + 1]) for i in range(len(d))])


def main():
    fl = collections.defaultdict(list)
    for p in b.pieces():
        fl[p[0], p[1] // 1000].append(p)
    groups = []
    for v in fl.values():
        cut = np.flatnonzero(np.diff([p[1] for p in v]) != 1) + 1
        groups += [[v[i] for i in g] for g in np.split(np.arange(len(v)), cut)]
    berne = Parallel(12)(delayed(f.berne_flight)(g) for g in groups)
    sets = {"Berne": berne, "DDL": [(z[None], d) for z, d, *_ in c.C["ddl"]]}
    rules = {**f.RULES, "2 or 15": ("two", (2, 15)), "2 or 30": ("two", (2, 30))}
    out = {}
    for name, (m, ns) in rules.items():
        bg = [c.mix(z[None], m) for z in c.C["tau"]]
        r = c.Rule(ns, bg)
        for s, runs in sets.items():
            on, d = np.concatenate([r(c.mix(z, m)) for z, _ in runs]), np.concatenate([q for _, q in runs])
            lo = np.concatenate([least(q) for _, q in runs])
            v = {"all 50-150": (d >= 50) & (d < 150), "50-150, far all minute (50+)": (d >= 50) & (d < 150) & (lo >= 50),
                 "50-100, far all minute (50+)": (d >= 50) & (d < 100) & (lo >= 50), "100-150, far all minute (75+)": (d >= 100) & (d < 150) & (lo >= 75),
                 "150+, far all minute (100+)": (d >= 150) & (lo >= 100)}
            out[f"{name}, {s}"] = q = {k: [float(on[w].mean()) if w.any() else None, int(w.sum())] for k, w in v.items()}
            print(f"{name:9s}{s:6s}", {k: (None if p is None else round(p, 2), n) for k, (p, n) in q.items()}, flush=True)
        rng, stay = np.random.default_rng(0), []
        near = [c.mix(z[None], m)[d < 50] for z, d, *_ in c.C["ddl"] if (d < 50).sum() >= 60]
        for z in near:
            for _ in range(20):
                q = bg[rng.integers(len(bg))][:120]
                on = r(np.r_[z[-60:], q])[60:]
                stay.append(int(np.argmin(np.r_[on, False])))
        out[f"{name}, alert stays on"] = np.percentile(stay, [50, 90]).tolist()
        print("         alert stays on after a near drone, seconds (median, 90%):", out[f"{name}, alert stays on"])
    (data.ROOT / "results" / "combine_memory.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
