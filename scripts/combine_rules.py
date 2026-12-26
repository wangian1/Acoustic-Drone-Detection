"""One rule that is fast for near drones and patient for far ones, and its limit.

Goal set by the user: +30 points at long distance (DDL, 50-150 m), and alerts
for nearby drones in under 3 seconds. Alerts fire if ANY of several averages
(say 2 and 30 seconds) is over its own threshold. All rules get the same budget
on TAU background as the 5-second rule: at most 0.25% of the time and at most 3
false alerts per hour.

Choice without peeking: DDL is split by drone (Mini 2, Phantom 4). Models and
windows are chosen on one, reported on the other, both ways round. A candidate
must alert within 2 whole seconds of drone sound (under 3 s after arrival,
wherever in a second it arrives) at least as often as the 5-second rule does
within 3, less 0.02 (sources averaged, drones never heard).

Limit: "oracle" gives each distance band its own best window length and its own
threshold, with the answer known. It is a limit for one average of these
models' scores, not for other models, and it includes the memory effect measured
in combine_memory.py. "independent" is the best possible test (summed likelihood ratio) if
every second brought new information, which real seconds do not.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
from ml_project import data  # noqa: E402

SHARE, PER_HOUR, BINS = 0.0025, 3.0, [(0, 25), (25, 50), (50, 100), (100, 150), (150, 250)]
C = pd.read_pickle(data.PROCESSED / "combine_scores.pkl")
MIXES = {"live": ("live",), "two": ("two",), "live+two": ("live", "two"), "live+more": ("live", "more"), "live+more+two": ("live", "more", "two"),
         "live+hp": ("live", "hp"), "all": ("live", "more", "two", "hp")}
RULES = [(5,), (30,)] + [tuple(sorted(set(q))) for q in itertools.chain(
    itertools.product((1, 2, 3), (15, 20, 30, 45, 60)), itertools.product((1, 2, 3), (5, 8), (15, 20, 30, 45, 60)))]


def mix(z, m):
    return np.mean([z[q] for q in MIXES[m]], 0)


def mean_of(z, n):
    c, i = np.r_[0, np.cumsum(z)], np.arange(1, len(z) + 1)
    r = (c[i] - c[np.maximum(0, i - n)]) / np.minimum(i, n)
    r[:min(n, 5) - 1] = -np.inf          # too little sound yet
    return r


def cost(on, starts):
    """(share of time, alerts per hour) of one long on/off array."""
    rise = on & ~np.r_[False, on[:-1]]
    rise[starts] = on[starts]
    return on.mean(), rise.sum() / (len(on) / 3600)


class Rule:
    """Thresholds for the windows `ns`, equal shares, scaled so that together they fit the budget."""

    def __init__(self, ns, bg):
        self.ns, starts = ns, np.cumsum([0] + [len(z) for z in bg[:-1]])
        m = [np.concatenate([mean_of(z, n) for z in bg]) for n in ns]
        s = [np.sort(v) for v in m]
        lo, hi = 0.0, SHARE
        for _ in range(14):
            q = (lo + hi) / 2
            t = [v[min(len(v) - 1, int(np.ceil(len(v) * (1 - q))))] for v in s]
            a, b = cost(np.any([v > w for v, w in zip(m, t)], 0), starts)
            lo, hi = (q, hi) if a <= SHARE and b <= PER_HOUR else (lo, q)
        self.t = [v[min(len(v) - 1, int(np.ceil(len(v) * (1 - lo))))] for v in s]

    def __call__(self, z):
        return np.any([mean_of(z, n) > t for n, t in zip(self.ns, self.t)], 0)


def delays(rule, bg, near, rng):
    """Whole seconds of drone sound needed after 60 s of background, inf if none in 30 s."""
    out = []
    for z in near:
        for i in range(0, max(1, len(z) - 9), 5):
            b = bg[rng.integers(len(bg))]
            j = rng.integers(0, max(1, len(b) - 60))
            b = b[j:j + 60]
            on = rule(np.r_[b, z[i:i + 30]])
            if on[len(b) - 1]:
                continue
            h = np.flatnonzero(on[len(b):])
            out.append(h[0] + 1 if len(h) else np.inf)
    return np.array(out)


def evaluate(m, ns, detail=False):
    """Averages over the folds (or the final models, for mixes that have them)."""
    ks = [None] + list(range(5)) if set(MIXES[m]) <= {"live", "two"} else list(range(5))
    R, res = {}, {}
    for k in ks:
        bg = [mix(z[k], m) for z in C["tau"]]
        R[k] = (Rule(ns, bg), bg)
    use = [None] if None in ks else ks          # DDL is new to every model: use the final ones if there are any
    for drone in ("MINI", "PRO4"):
        got = {}
        for z, d, _, model in C["ddl"]:
            if model == drone:
                on = np.mean([R[k][0](mix(z[k], m)) for k in use], 0)
                got.setdefault("on", []).append(on)
                got.setdefault("d", []).append(d)
        on, d = np.concatenate(got["on"]), np.concatenate(got["d"])
        res[drone] = {f"{lo}-{hi}": float(on[(d >= lo) & (d < hi)].mean()) for lo, hi in [*BINS, (50, 150)] if ((d >= lo) & (d < hi)).any()}
    by = {}
    for s in {q[0] for q in C["near"]}:
        k = next(q[1] for q in C["near"] if q[0] == s)
        zs = []
        for q in C["near"]:
            if q[0] == s:
                v = mix(q[3], m)
                zs.append(v if q[2] is None else v[max(0, int(q[2]) - 3):int(q[2]) + 4])       # flyover: 3 s either side of the pass
        by[s] = delays(R[k][0], R[k][1], zs, np.random.default_rng(0))
    res["within 2 s"], res["within 3 s"] = (float(np.mean([(v <= n).mean() for v in by.values()])) for n in (2, 3))
    if detail:
        res["by source"] = {s: {"within 2 s": float((v <= 2).mean()), "within 3 s": float((v <= 3).mean()), "median": float(np.median(v)), "n": len(v)} for s, v in by.items()}
        seg = []                              # DDL, arrival at a given distance
        for lo, hi in ((0, 25), (25, 50)):
            zs = []
            for z, d, _, _ in C["ddl"]:
                ok = np.flatnonzero((d >= lo) & (d < hi))
                for g in np.split(ok, np.flatnonzero(np.diff(ok) > 1) + 1):
                    if len(g) >= 5:
                        zs.append(g)
                        seg.append((lo, z, g))
        for lo in (0, 25):
            v = np.concatenate([delays(R[k][0], R[k][1], [mix(z[k], m)[g] for q, z, g in seg if q == lo], np.random.default_rng(1)) for k in use])
            res[f"DDL arrival {lo}-{lo + 25} m"] = {"within 2 s": float((v <= 2).mean()), "within 3 s": float((v <= 3).mean()), "median": float(np.median(v))}
        for name in ("tau", "road", "flip"):
            zs = [[mix(z[k], m) for z in C[name]] for k in use]
            q = np.mean([cost(np.concatenate([R[k][0](z) for z in v]), np.cumsum([0] + [len(z) for z in v[:-1]])) for k, v in zip(use, zs)], 0)
            res["false " + name] = {"share of time": float(q[0]), "per hour": float(q[1])}
        h = np.random.default_rng(0).permutation(len(C["tau"])) % 2           # thresholds from half the places, counted on the rest
        res["false on unseen places"] = np.mean([[cost(np.concatenate([Rule(ns, [z for z, q in zip(R[k][1], h) if q == s])(z) for z, q in zip(R[k][1], h) if q != s]), [0])
                                                 for s in (0, 1)] for k in use], (0, 1)).tolist()
        res["thresholds"] = {str(k): dict(zip(map(str, ns), map(float, R[k][0].t))) for k in use}
    return res


def oracle(m, bands=BINS):
    ks = [None] if set(MIXES[m]) <= {"live", "two"} else list(range(5))
    out, rng = {}, np.random.default_rng(0)
    for lo, hi in bands:
        best, ind = {}, {}
        for n in (1, 2, 3, 5, 10, 20, 30, 60, 120):
            p, q = [], []
            for k in ks:
                bg = np.sort(np.concatenate([mean_of(mix(z[k], m), n) for z in C["tau"]]))
                t = bg[int(np.ceil(len(bg) * (1 - SHARE)))]
                v = np.concatenate([mean_of(mix(z[k], m), n)[(d >= lo) & (d < hi)] for z, d, _, _ in C["ddl"]])
                p.append((v > t).mean())
                if k == ks[0] and n <= 30:
                    b1 = np.concatenate([mix(z[k], m) for z in C["tau"]])
                    d1 = np.concatenate([mix(z[k], m)[(d >= lo) & (d < hi)] for z, d, _, _ in C["ddl"]])
                    e = np.linspace(-12, 14, 40)
                    llr = np.log((np.histogram(d1, e)[0] + 0.5) / len(d1) / ((np.histogram(b1, e)[0] + 0.5) / len(b1)))
                    f = lambda x: llr[np.clip(np.digitize(x, e) - 1, 0, len(llr) - 1)]  # noqa: B023, E731
                    L0, L1 = (np.sort(f(rng.choice(x, (40000, n))).sum(1)) for x in (b1, d1))
                    q.append(float((L1 > L0[int(40000 * (1 - SHARE))]).mean()))
            best[n] = float(np.mean(p))
            if q:
                ind[n] = q[0]
        out[f"{lo}-{hi}"] = {"oracle": best, "independent": ind}
    return out


def main():
    out, keys = {}, [(m, ns) for m in MIXES for ns in RULES]
    tab = dict(zip(keys, Parallel(16)(delayed(evaluate)(*k) for k in keys)))
    base = tab["live", (5,)]
    need = base["within 3 s"] - 0.02
    print("base", base)
    for tune, test in (("MINI", "PRO4"), ("PRO4", "MINI")):
        ok = {k: v for k, v in tab.items() if v["within 2 s"] >= need}
        print(f"\n{len(ok)} of {len(tab)} candidates are fast enough (need {need:.3f} within 2 s); best on {tune}:")
        for k in sorted(ok, key=lambda k: -ok[k][tune]["50-150"])[:6]:
            print(f"   {k[0]:14s} {str(k[1]):14s} {tune} {base[tune]['50-150']:.2f}>{ok[k][tune]['50-150']:.2f}  {test} {base[test]['50-150']:.2f}>{ok[k][test]['50-150']:.2f}  fast {ok[k]['within 2 s']:.2f}")
        k = max(tab, key=lambda k: tab[k][tune]["50-150"])
        print("   without the speed demand:", k, tab[k][tune]["50-150"], tab[k][test]["50-150"], "fast", tab[k]["within 2 s"])
        if ok:
            w = max(ok, key=lambda k: ok[k][tune]["50-150"])
            out[f"chosen on {tune}"] = {"mix": w[0], "windows": w[1], **evaluate(*w, detail=True)}
    out["base"] = evaluate("live", (5,), detail=True)
    for k, v in out.items():
        print("\n" + k, json.dumps(v, indent=None))
    out["oracle"] = {m: oracle(m, [*BINS, (50, 150)]) for m in ("live", "live+more+two", "all")}
    for m, v in out["oracle"].items():
        for b, q in v.items():
            print(m, b, "oracle", {n: round(x, 2) for n, x in q["oracle"].items()}, "independent", {n: round(x, 2) for n, x in q["independent"].items()})
    out["all"] = {f"{m} {ns}": v for (m, ns), v in tab.items()}
    (data.ROOT / "results" / "combine_rules.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
