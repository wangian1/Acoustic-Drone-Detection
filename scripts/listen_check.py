"""Is the gain from longer averages in listen_test.py real? Three doubts.

1. Counting false alerts per hour favours long averages: one that lasts for
   minutes counts once. Here every rule gets the same share of background time
   in false alert as the 5-second rule instead.
2. Steady sounds may fool a long average: IDMT-Traffic, all clips of one site
   and microphone end to end, and the Flip set's outdoor background (partly
   trained on).
3. The live threshold (2.34) was set on nine recording devices, listen_test's on
   one. "strict" raises every threshold by the same step, 2.34 minus the 5-second one.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import listen_test as l  # noqa: E402

from ml_project import data, pool  # noqa: E402

RULES = (5, 10, 15, 20, 30)


def traffic(paths):
    x = [pool.first_channel(p) for p in paths]
    return l.live(np.concatenate([w[:len(w) // l.SR * l.SR] for w in x]))


def main():
    c = l.collect()
    tau = [z["live"] for z in c["tau"]]
    runs = [(z, d) for z, d in c["ddl"] if len(z) >= l.MIN]
    dist = [d[l.MIN - 1:] for _, d in runs]
    by = collections.defaultdict(list)
    for p in sorted((data.RAW / "idmt_traffic" / "IDMT_Traffic" / "audio").glob("*.wav")):
        n = p.stem.split("_")
        by[n[1], "SE" if "SE" in n else "ME", p.stem[-3:]].append(p)
    road = Parallel(12)(delayed(traffic)(v[i:i + 150]) for v in by.values() for i in range(0, len(v), 150))
    flip = [z[:, 0] for z in c["flip"]]
    share = lambda zs, n, t: float(np.concatenate([l.mean_of(z, n) >= t for z in zs if len(z) >= l.MIN]).mean())  # noqa: E731
    base, out = l.threshold([l.mean_of(z, 5) for z in tau], l.TARGET), {}
    budget = share(tau, 5, base)
    for way in ("same alerts per hour", "same time in alert", "strict"):
        print(way)
        for n in RULES:
            m = [l.mean_of(z, n) for z in tau]
            t = float(np.quantile(np.concatenate(m), 1 - budget)) if way == "same time in alert" else l.threshold(m, l.TARGET)
            t += l.CFG["threshold_logit"] - base if way == "strict" else 0
            on = [np.stack([l.mean_of(z[:, q], n) >= t for q in range(8)]).mean(0) for z, _ in runs]
            r = l.by_distance(on, dist) | {"threshold": t, "tau time": share(tau, n, t), "tau per hour": l.alerts([q >= t for q in m]),
                                           "road time": share(road, n, t), "road per hour": l.alerts([l.mean_of(z, n) >= t for z in road if len(z) >= l.MIN]),
                                           "flip time": share(flip, n, t)}
            out[f"{way}, {n}"] = r
            print(f"  {n:2d} s thr {t:5.2f}  " + "  ".join(f"{b} {r[b]:.2f}" for b in ("0-50 m", "50-100 m", "100-150 m", "50-150 m"))
                  + f" | false: TAU {r['tau time']:.4f} of time {r['tau per hour']:.1f}/h, road {r['road time']:.4f} {r['road per hour']:.1f}/h, flip field {r['flip time']:.4f}", flush=True)
    (data.ROOT / "results" / "listen_check.json").write_text(json.dumps(out, indent=2))
    print("hours of road", sum(map(len, road)) / 3600)


if __name__ == "__main__":
    main()
