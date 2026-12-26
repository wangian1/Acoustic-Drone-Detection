"""Remove rumble below 60 Hz everywhere, then test DDL again.

ddl_test.py gave a false pass: its models heard wind rumble, not drones. Here
every clip, drone or not, is high-passed at 60 Hz in training and in use, so
rumble is no clue. Two versions, 5 folds x 3 seeds each, against the live
recipe: "hp" (filter only) and "hp_ddl" (filter and DDL).

A version passes if ALL hold, fixed before training (average of 3 seeds):
  range     Salford at 50-100 m up by at least 0.10
  traffic   traffic false alarms not up
  near      mean Pd at 1% FA down by at most 0.03
  falls     Salford detection does not rise with distance: 50-100 m is at most
            0.05 above 0-50 m, and 100-260 m at most 0.05 above 50-100 m
  rumble    loud rumble added to held-out background (10 dB above it) raises
            its false alarms by at most 0.01
Salford has served three tests already, so a pass only earns a look by hand
and then the final test on Berne.

RESULT: neither passed. "hp" gave no range; "hp_ddl" lost 0.041 on normal clips.
Its gain at distance also vanished when sound below 200 Hz was removed.

    rumble_test.py train VERSION FOLD SEED | final   (scripts/rumble_test.sh runs all)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402
import ddl_test as d  # noqa: E402
import far_test as f  # noqa: E402
import far_tune as g  # noqa: E402

from ml_project import data  # noqa: E402

CUT, SEEDS, VERSIONS = 60, (0, 1, 2), {"hp": False, "hp_ddl": True}
BINS = [(0, 50), (50, 100), (100, 260)]


def rumble_clips(sc, clips, dist):
    """Held-out background of Salford's fold, plain and with far Salford rumble (<125 Hz) 10 dB above it."""
    rng = np.random.default_rng(0)
    j = rng.permutation(np.flatnonzero((sc.fold == a.SALFORD) & (sc.t.label == 0).to_numpy()))[:1000]
    norm = lambda v: v / (v.std(1, keepdims=True) + 1e-9)  # noqa: E731
    r = norm(sosfiltfilt(butter(8, 125, fs=data.SR, output="sos"), clips[dist >= 100] / 32768, axis=1))
    mix = norm(sc.audio[j] / 32768) + r[rng.integers(0, len(r), len(j))] * 10 ** 0.5
    return sc.audio[j], np.round(mix / np.abs(mix).max(1, keepdims=True) * 0.9 * 32767).astype(np.int16)


def final():
    sc, names = g.Scorer(), (g.LIVE, *VERSIONS)
    ms = {n: {k: sc.measure(n, k, SEEDS) for k in a.FOLDS} for n in names}
    tab = {n: g.summary(list(v.values())) for n, v in ms.items()}
    clips, dist, flight = f.flyovers()
    plain, mixed = rumble_clips(sc, clips, dist)
    res = {"summary": tab, "folds": ms, "salford": {}, "rumble": {}, "checks": {}, "pass": {}}
    hit = {}
    for n in names:
        z = lambda c: np.mean([f.parallel(f.score_clips, g.folder(n, a.SALFORD, s), c) for s in SEEDS], 0)  # noqa: B023, E731
        thr, q = ms[n][a.SALFORD], z(clips)
        hit[n] = q >= thr["thr"]
        res["salford"][n] = {key: {f"{lo}-{hi} m": float((q >= thr[key])[(dist >= lo) & (dist < hi)].mean()) for lo, hi in BINS}
                             for key in ("thr", "thr_traffic")}
        res["rumble"][n] = [float((z(c) >= thr["thr"]).mean()) for c in (plain, mixed)]
        print(f"{n:7s} normal {tab[n]['pd1']:.3f}  traffic {tab[n]['traffic']:.4f}  simulated {tab[n]['sim']:.3f}  "
              f"background {res['rumble'][n][0]:.3f}, with rumble {res['rumble'][n][1]:.3f}")
        for key, v in res["salford"][n].items():
            print(f"        Salford, {'1% reserved' if key == 'thr' else '1% traffic '}  " + "  ".join(f"{b} {p:.2f}" for b, p in v.items()))
    live, mid = tab[g.LIVE], (dist >= 50) & (dist < 100)
    for n in VERSIONS:
        s, o = list(res["salford"][n]["thr"].values()), res["salford"][g.LIVE]["thr"]["50-100 m"]
        c = {"range": s[1] - o >= 0.10, "traffic": tab[n]["traffic"] <= live["traffic"], "near": tab[n]["pd1"] >= live["pd1"] - 0.03,
             "falls": s[1] <= s[0] + 0.05 and s[2] <= s[1] + 0.05, "rumble": res["rumble"][n][1] - res["rumble"][n][0] <= 0.01}
        ci = f.gain_interval(hit[n][mid], hit[g.LIVE][mid], flight[mid])
        res["checks"][n], res["pass"][n] = c | {"gain_95": ci}, all(c.values())
        print(f"{n}: {c}  50-100 m change 95% [{ci[0]:+.2f}, {ci[1]:+.2f}]  PASS: {res['pass'][n]}", flush=True)
    (data.ROOT / "results" / "rumble_test.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "train":
        n, k, s, *trial = sys.argv[2:]
        d.fit(int(k), int(s), int(trial[0]) if trial else None, name=n, use_ddl=VERSIONS[n], cut=CUT)
    else:
        final()
