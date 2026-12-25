"""Two cheap ways to improve the small model: average models, average seconds.

1. Models. A third copy (seed 2) is trained per fold and the mean logit of the
   three INT8 copies is compared with the copies on their own. The number
   three was fixed beforehand. Rule fixed beforehand: worth using if the gain
   in Pd at 1% FA over the mean single copy is at least 0.03.
2. Seconds. Alert rules are compared on continuous audio at the same number of
   false alerts per hour. "k of n" votes are what the live detector uses now;
   "mean of m" averages the last m scores. Both are a rolling score, because
   "k of the last n fired" is the same as "k-th largest of the last n >=
   threshold". Background: TAU Mobile streets and rooms, never trained on by
   this model. Each fold's rule is chosen on the other four folds.

Needs scripts/improve_small.py. Resumable.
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

sys.path.insert(0, str(Path(__file__).parent))
from distill_and_export import onnx_scores  # noqa: E402
from improve_small import CACHE, CANDIDATES, SALFORD, Teachers  # noqa: E402
from run_ladder import per_source, source_weights  # noqa: E402

from ml_project import data, extra, pool  # noqa: E402
from ml_project.augment import ALL  # noqa: E402
from ml_project.deploy import OnnxDetector, export  # noqa: E402
from ml_project.models import YamnetDetector, train  # noqa: E402

SR, SEEDS, FOLDS = data.SR, (0, 1, 2), range(5)
PICK = CANDIDATES["yamnet gentler + new"]
RULES = {f"{k} of {n}": (k, n) for k, n in ((1, 1), (2, 3), (3, 5), (4, 5))} | {f"mean of {m}": m for m in (2, 3, 5)}
PER_HOUR = (1, 3, 10)
WARM = 4                 # seconds skipped at the start, so every rule has its full history
N_TAU = 6000


def folder(k, s):
    return data.PROCESSED / (f"export_v2_fold{k}" + (f"_s{s}" if s else ""))


def train_third(t, audio):
    te, ta = data.load("extra")
    ta, fold = np.asarray(ta), t.fold.to_numpy()
    for k in FOLDS:
        done = folder(k, 2) / "done"
        if done.exists():
            continue
        tr = np.flatnonzero((fold >= 0) & (fold != k))
        use = ~te.model.isin(extra.IN_SALFORD).to_numpy() if k == SALFORD else np.ones(len(te), bool)
        tt, x = pd.concat([t.iloc[tr], te[use]], ignore_index=True), np.concatenate([audio[tr], ta[use]])
        y = tt.label.to_numpy()
        tag = "no_salford_models" if k == SALFORD else "all"
        teacher = Teachers([data.PROCESSED / "extra_runs" / f"{tag}_{k}_s{s}.pt" for s in range(3)])
        m = train(YamnetDetector(), x, y, ALL, epochs=PICK.epochs, lr=PICK.lr, seed=2,
                  weights=source_weights(tt), teacher=teacher)
        rng = np.random.default_rng(0)
        export(m, folder(k, 2), x[np.r_[rng.choice(np.flatnonzero(y == 1), 100), rng.choice(np.flatnonzero(y == 0), 100)]])
        done.touch()
        print("trained fold", k, flush=True)


def average_models(t, audio):
    fold = t.fold.to_numpy()
    cal, res = np.flatnonzero(fold == -1), collections.defaultdict(dict)
    for k in FOLDS:
        test = np.flatnonzero(fold == k)
        idx = np.r_[test, cal]
        z = np.stack([onnx_scores(folder(k, s), "model_int8.onnx", audio[idx]) for s in SEEDS])
        for name, v in [*((f"copy {s}", z[s]) for s in SEEDS), ("average of 3", z.mean(0))]:
            full = np.full(len(t), np.nan)
            full[idx] = v
            res[name] |= per_source(t, full, test, cal)
    out = {n: {"sources": d, "summary": {m: float(np.mean([r[m] for r in d.values()])) for m in d["dad"]}}
           for n, d in res.items()}
    for n, d in out.items():
        print(f"{n:13s} " + "  ".join(f"{m} {v:.3f}" for m, v in d["summary"].items()), flush=True)
    a, one = out["average of 3"]["sources"], [out[f"copy {s}"]["sources"] for s in SEEDS]
    for s in a:
        print(f"  {s:9s} single {np.mean([o[s]['pd1'] for o in one]):.2f}  average {a[s]['pd1']:.2f}")
    gain = out["average of 3"]["summary"]["pd1"] - np.mean([out[f"copy {s}"]["summary"]["pd1"] for s in SEEDS])
    out["gain"], out["worth_using"] = float(gain), bool(gain >= 0.03)
    print("gain", round(gain, 3), "worth using:", out["worth_using"], flush=True)
    return out


def logits(dets, x):
    """(models, seconds) logits, one per second."""
    w = [x[i:i + SR] for i in range(0, len(x) - SR + 1, SR)]
    return np.array([[d.logit(c) for c in w] for d in dets], np.float32)


def tau_scores(names):
    """(clips, folds x seeds, 10) logits; every worker loads its own models."""
    dets, zips, out = [OnnxDetector(folder(k, s)) for k in FOLDS for s in SEEDS], {}, []
    import librosa
    for p, n in names:
        z = zips.setdefault(p, zipfile.ZipFile(p))
        x, sr = sf.read(io.BytesIO(z.read(n)), dtype="float32", always_2d=True)
        out.append(logits(dets, librosa.resample(x[:, 0], orig_sr=sr, target_sr=SR))[:, :10])
    return np.stack(out)


def rolling(z, rule):
    """Score at each second from WARM on; z has time on its last axis."""
    q = RULES[rule]
    n = q if isinstance(q, int) else q[1]
    w = np.lib.stride_tricks.sliding_window_view(z, n, axis=-1)[..., WARM - n + 1:, :]
    return w.mean(-1) if isinstance(q, int) else np.sort(w, axis=-1)[..., -q[0]]


def alerts_per_hour(r, thr):
    on = r >= thr
    return (on[:, 0].sum() + (on[:, 1:] & ~on[:, :-1]).sum()) / (r.size / 3600)


def threshold(r, target):
    """Lowest threshold with at most `target` false alerts per hour."""
    lo, hi = float(np.quantile(r, 0.5)), float(r.max()) + 1e-3
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if alerts_per_hour(r, mid) <= target else (mid, hi)
    return hi


def average_seconds():
    names = []
    for p in sorted((data.RAW / "tau_mobile").glob("*.audio.*.zip")):
        with zipfile.ZipFile(p) as z:
            names += [(p, n) for n in z.namelist() if n.endswith(".wav")]
    pick = np.random.default_rng(0).permutation(len(names))[:N_TAU]
    cache = CACHE / "tau_seconds.npy"
    if not cache.exists():
        np.save(cache, np.concatenate(Parallel(data.WORKERS)(delayed(tau_scores)([names[i] for i in p]) for p in np.array_split(pick, 60))))
    bg = np.load(cache).reshape(len(pick), len(FOLDS), len(SEEDS), 10)
    print(f"background: {len(pick)} clips, {len(pick) * (10 - WARM) / 3600:.1f} h scored after warm-up", flush=True)

    layout = {"idea": "SPCUP19_Idea*/*.wav", "nss": "SPCUP19_NSS*/task_audio_edited.wav",
              "agh": "SPCUP19_AGH_data/ego-noise/mic array/*.wav", "kul": "SPCUP19_KU*/*.wav",
              "kumamoto": "SPCUP19_Kum*/data1.wav", "leads": "SPCUP19_LEADS*/data/*.wav", "cooee": "SPCUP19_Shout*/*.wav"}
    streams = {s: [(pool.first_channel(p), None) for p in sorted(pool.DREGON.glob(g))] for s, g in layout.items()}
    # Flyovers: only the seconds within about 100 m of the microphone count.
    streams["salford"] = []
    for p in sorted((data.RAW / "salford").glob("Ed_*_F15_*_M5.wav")):
        x = data.load_audio(p)
        streams["salford"].append((x, pool.closest_second(x)))
    drone = {}
    for s, xs in streams.items():
        dets = [OnnxDetector(folder(pool.SOURCE_FOLD[s], q)) for q in SEEDS]
        for x, c in xs:
            z = logits(dets, x)
            if z.shape[1] <= WARM:
                continue
            sec = np.arange(WARM, z.shape[1])
            near = np.ones(len(sec), bool) if c is None else np.abs(sec + 0.5 - c) <= 6.6
            drone.setdefault(s, []).append((z, near))

    def caught(s, use, rule, target):
        """Share of drone seconds in alert; `use` picks the copies to average."""
        k = pool.SOURCE_FOLD[s]
        thr = threshold(rolling(bg[:, k][:, use].mean(1), rule), target)
        return float(np.mean(np.concatenate([(rolling(z[use].mean(0), rule) >= thr)[near] for z, near in drone[s]])))

    out = {}
    for target in PER_HOUR:
        for label, groups in (("one copy", [[0], [1], [2]]), ("average of 3", [[0, 1, 2]])):
            tab = {r: {s: float(np.mean([caught(s, g, r, target) for g in groups])) for s in drone} for r in RULES}
            # Choose each fold's rule on the other folds' drones only.
            cross = {}
            for s in drone:
                others = [q for q in drone if pool.SOURCE_FOLD[q] != pool.SOURCE_FOLD[s]]
                best = max(RULES, key=lambda r: np.mean([tab[r][q] for q in others]))
                cross[s] = (best, tab[best][s])
            out[f"{target}/h, {label}"] = {"rules": tab, "chosen": cross}
            print(f"\n{target} false alerts per hour, {label}")
            for r, v in tab.items():
                print(f"  {r:10s} mean {np.mean(list(v.values())):.3f}  " + "  ".join(f"{s} {q:.2f}" for s, q in v.items()))
            print(f"  chosen elsewhere: mean {np.mean([v for _, v in cross.values()]):.3f}  ({dict(collections.Counter(b for b, _ in cross.values()))})", flush=True)
    return out


def main():
    t, audio = data.load("pool")
    audio = np.asarray(audio)
    train_third(t, audio)
    out = {"models": average_models(t, audio)}
    out["seconds"] = average_seconds()
    (data.ROOT / "results" / "average_small.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
