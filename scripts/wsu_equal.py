"""Is the longer range after Western Sydney training real, or just more alerts?

Follow-up to wsu_test.py, made after seeing its result, on its cached scores.
Each version's two thresholds are raised together until, in each fold, false
time is at most 0.25% on traffic and 0.5% on held-out field sound. These limits
use the test sound itself, so this compares versions; it is not a setting to use.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import combine_rules as c  # noqa: E402
import wsu_test as t  # noqa: E402
from combine_memory import least  # noqa: E402

from ml_project import data, wsu  # noqa: E402

TRAFFIC, FIELD = 0.0025, 0.005


def measure(q, rule, pos, extra):
    def on(z):
        return np.any([c.mean_of(z, n) > h + extra for n, h in zip(rule.ns, rule.t)], 0)

    def share(zs):
        return float(np.concatenate(zs).mean())

    s = dict(zip(wsu.FLIGHTS, q["wsu"]))
    v = {"traffic": share([on(z) for z in q["road"]]),
         "field": share([on(s[n][pos[n][1]]) for n in ("nov", "oct")] + [on(s["mar2"][t.HALF + 1:1864])])}
    for n in ("nov", "oct"):
        d = pos[n][0]
        low = least(np.where(np.isnan(d), np.inf, d), 30)
        v[f"{n} 25-75"] = float(on(s[n])[(d >= 25) & (d < 75) & (low >= 25)].mean())
    v["ddl"] = share([on(z) for z in q["ddl"]])
    near = {}
    for source, close, z in q["near"]:
        sec = np.arange(len(z))
        near.setdefault(source, []).append(on(z)[sec >= 4 if close is None else np.abs(sec + 0.5 - close) <= 6.6])
    return v, {k: share(x) for k, x in near.items()}


def main():
    c.SHARE, c.PER_HOUR = 0.00127, 3.0
    pos = {n: wsu.load(n)[1:] for n in wsu.FLIGHTS}
    out = {}
    for name in ("live_recipe", "with_Air_3"):
        rows, near, extras = [], {}, []
        for k in range(5):
            q = pd.read_pickle(t.CACHE / f"{name}_{k}.pkl")
            rule = c.Rule((2, 30), q["tau"])
            for extra in np.arange(0, 15, 0.1):
                v, hidden = measure(q, rule, pos, extra)
                if v["traffic"] <= TRAFFIC and v["field"] <= FIELD:
                    break
            else:
                raise SystemExit(f"{name} fold {k}: no threshold meets the limits")
            rows.append(v)
            near |= hidden
            extras.append(round(float(extra), 1))
        out[name] = {q: float(np.mean([v[q] for v in rows])) for q in rows[0]} | {
            "near": float(np.mean(list(near.values()))), "near by source": near, "thresholds raised by": extras}
        print(name, json.dumps(out[name], indent=1), flush=True)
    (data.ROOT / "results" / "wsu_equal.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
