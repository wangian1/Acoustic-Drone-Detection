"""Both live settings on the Western Sydney flights, which no model has heard.

The recordings sit near -88 dBFS but have 32-bit precision, so the live silence
cutoff (made for 16-bit rounding) is not applied: this is what the detector
would do with the microphone level set properly. No threshold is changed.
Distances count only seconds where the drone was never closer than the band's
own lower limit within the last 30 s ("fresh"), and all seconds ("all").
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import combine_rules as c  # noqa: E402
import combine_scores as s  # noqa: E402
from combine_memory import least  # noqa: E402

from ml_project import data, wsu  # noqa: E402
from ml_project.deploy import load_config  # noqa: E402

NEW = load_config(data.ROOT / "config" / "detector_2or30.json")
BANDS = [(0, 25), (25, 50), (50, 75), (75, 100), (100, 150), (150, 200)]
SETTINGS = {"now": ("live", [(5, s.CFG["threshold_logit"])]), "2 or 30": ("two", [(q["seconds"], q["threshold"]) for q in NEW["rules"]]),
            "  2 s part": ("two", [(2, NEW["rules"][0]["threshold"])]), "  30 s part": ("two", [(30, NEW["rules"][1]["threshold"])])}


def part(name, k):
    x, d, f = wsu.load(name)
    a = max(0, k * 200 - 1)
    return {m: v[(k * 200 - a):] for m, v in s.score(x[a * data.SR:(k + 1) * 200 * data.SR], None).items()}, d, f


def main():
    out, tot = {}, {}
    S = {}
    for n in wsu.FLIGHTS:
        x, d, f = wsu.load(n)
        got = Parallel(6)(delayed(part)(n, k) for k in range(int(np.ceil(len(d) / 200))))
        S[n] = ({m: np.concatenate([g[0][m] for g in got]) for m in ("live", "two")}, d, f)
    pd.to_pickle(S, data.PROCESSED / "wsu_scores.pkl")
    for label, (m, rules) in SETTINGS.items():
        res, R = {}, {}
        for n, (z, d, f) in S.items():
            z = z[m]
            low = least(np.where(np.isnan(d), np.inf, d), 30)
            on = np.any([c.mean_of(z, w) >= t for w, t in rules], 0)
            free = {}
            for g in np.split(np.flatnonzero(f), np.flatnonzero(np.diff(np.flatnonzero(f)) > 1) + 1):       # each quiet stretch starts afresh
                q = np.any([c.mean_of(z[g], w) >= t for w, t in rules], 0)
                free["tail" if g[0] > 900 else "before take-off"] = q
            for key, q in free.items():
                res.setdefault("free", {})[f"{n} {key}"] = [float(q.mean()), len(q), int((np.diff(np.r_[0, q.astype(int)]) == 1).sum())]
            for lo, hi in BANDS:
                w = (d >= lo) & (d < hi)
                for kind, u in (("all", w), ("fresh", w & (low >= lo))):
                    if u.sum() >= 10:
                        res.setdefault(kind, {}).setdefault(f"{lo}-{hi}", {})[n] = [float(on[u].mean()), int(u.sum())]
        out[label] = res
        print(label)
        print("   false:", {k: f"{v[0]:.1%} of {v[1]} s, {v[2]} alerts" for k, v in res["free"].items()})
        for kind in ("all", "fresh"):
            print(f"   {kind:5s}", {b: f"{sum(p * q for p, q in v.values()) / sum(q for _, q in v.values()):.0%} ({' '.join(f'{k} {p:.0%}' for k, (p, _) in v.items())})" for b, v in res[kind].items()})
    for n, (z, d, f) in S.items():
        print(n, "median score, drone-free", {m: round(float(np.median(v[f])), 1) for m, v in z.items()},
              "by distance", {f"{lo}-{hi}": round(float(np.median(z["two"][(d >= lo) & (d < hi)])), 1) for lo, hi in BANDS if ((d >= lo) & (d < hi)).any()})
    (data.ROOT / "results" / "field_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
