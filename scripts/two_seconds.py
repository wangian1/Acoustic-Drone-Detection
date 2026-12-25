"""Would two-second clips beat one-second clips? Practice scores only.

Every training clip is lengthened with the second that follows it (or the one
before). Where the source has no neighbour, the clip is mirrored; training
mirrors random clips of both classes too, so mirroring is no clue.

Comparison: YAMNet without a teacher, the live recipe otherwise, trained with
two folds left out and scored on those folds' continuous drone recordings,
3 seeds averaged. Both lengths remember 5 seconds: the mean of five 1 s scores
against the mean of four overlapping 2 s scores. Measure: share of drone time
in alert at 3 false alerts per hour on TAU Mobile. Fixed beforehand: train the
full version with teachers only if 2 s wins by at least 0.03.
"""
import io
import itertools
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402

from ml_project import data, extra, pool  # noqa: E402
from ml_project.augment import ALL  # noqa: E402
from ml_project.models import YamnetDetector, predict, train  # noqa: E402

SR, SEEDS, OUT = data.SR, (0, 1, 2), data.PROCESSED / "two_seconds"
WINDOWS = {1: 5, 2: 4}            # clip seconds -> scores averaged; both span 5 s


def i16(x):
    return np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16)


def mirror(w):
    return np.r_[w, w[::-1]]


def recordings():
    """(audio, window starts) for everything the pool was cut from."""
    by = {}
    for p, *_ in data.iter_dad():
        by.setdefault(re.sub(r"\d+_?$", "", p.stem), []).append(p)
    for paths in by.values():
        xs = [data.load_audio(p) for p in sorted(paths)]
        for x, nxt in zip(xs, xs[1:] + [None]):
            # Join files that are slices of one recording: no jump at the seam.
            if nxt is not None and len(x) > SR and abs(nxt[0] - x[-1]) <= 4 * np.abs(np.diff(x)).mean() + 1e-4:
                yield np.r_[x, nxt], [0]
            else:
                yield x, None
    for p in sorted((data.RAW / "salford").glob("Ed_*.wav")):
        x = data.load_audio(p)
        if "_F15_" in p.stem:
            c = int(pool.closest_second(x) * SR)
            x = x[max(0, c - 3 * SR):c + 3 * SR]
        yield x, None
    for p in sorted(pool.DREGON.rglob("*.wav")):
        yield pool.first_channel(p), None
    for p, *_ in data.iter_esc():
        yield data.load_audio(p), None
    for p in sorted((data.RAW / "tut2017").rglob("*.wav")):
        yield data.load_audio(p), None


def lengthen_pool(t, audio):
    want = {audio[i].tobytes(): i for i in range(len(t))}
    out, found = np.empty((len(t), 2 * SR), np.int16), np.zeros(len(t), int)
    for x, starts in recordings():
        for s in starts if starts is not None else range(0, len(x), SR):
            w = x[s:s + SR]
            if len(w) < SR:
                continue
            i = want.get(i16(w).tobytes())
            if i is None or found[i]:
                continue
            if s + 2 * SR <= len(x):
                out[i], found[i] = i16(x[s:s + 2 * SR]), 2
            elif s >= SR:
                out[i], found[i] = i16(x[s - SR:s + SR]), 2
    for i in np.flatnonzero(found == 0):
        out[i] = mirror(audio[i])
    # One source is 0.5 s clips mirrored twice; do the same to some backgrounds.
    rng = np.random.default_rng(0)
    bg = np.flatnonzero((t.label == 0).to_numpy() & (t.fold >= 0).to_numpy())
    for i in rng.choice(bg, len(bg) // 10, replace=False):
        out[i] = mirror(mirror(out[i][:SR // 2]))
    print("share of clips with a real second second:")
    print((pd.Series(found == 2).groupby([t.label, t.source]).mean()).round(2).to_string(), flush=True)
    return out


def lengthen_extra(ta):
    short = extra.SR
    out, k = np.empty((len(ta), 2 * SR), np.int16), 0

    def pick(z, name, n):
        x, sr = sf.read(io.BytesIO(z.read(name)), dtype="float32", always_2d=True)
        x = extra.librosa.resample(x[:, 0], orig_sr=sr, target_sr=short)
        starts = np.linspace(min(SR, len(x) // 10), len(x) - 2 * SR, n).astype(int)
        return [x[i:i + 2 * SR] for i in np.unique(starts[starts >= 0])]
    old, extra.pick = extra.pick, pick
    for _, ws in extra.items():
        for w in ws:
            if w[:SR].std() >= data.SILENCE_RMS:
                out[k], k = i16(w), k + 1
    extra.pick = old
    assert k == len(ta) and np.array_equal(out[:, :SR], ta)
    return out


def tau_audio():
    path = OUT / "tau.npy"
    if not path.exists():
        names = []
        for p in sorted((data.RAW / "tau_mobile").glob("*.audio.*.zip")):
            with zipfile.ZipFile(p) as z:
                names += [(p, n) for n in z.namelist() if n.endswith(".wav")]
        names = [names[i] for i in np.random.default_rng(0).permutation(len(names))[:a.N_TAU]]
        m = np.lib.format.open_memmap(path, "w+", np.int16, (len(names), 10 * SR))

        def read(some):
            import librosa
            out = []
            for p, n in some:
                with zipfile.ZipFile(p) as z:
                    x, sr = sf.read(io.BytesIO(z.read(n)), dtype="float32", always_2d=True)
                out.append(i16(librosa.util.fix_length(librosa.resample(x[:, 0], orig_sr=sr, target_sr=SR), size=10 * SR)))
            return np.stack(out)
        for i in range(0, len(names), 1000):
            m[i:i + 1000] = np.concatenate(Parallel(10)(delayed(read)(names[j:j + 100]) for j in range(i, min(i + 1000, len(names)), 100)))
        m.flush()
    return np.load(path, mmap_mode="r")


def drone_streams():
    layout = {"idea": "SPCUP19_Idea*/*.wav", "nss": "SPCUP19_NSS*/task_audio_edited.wav",
              "agh": "SPCUP19_AGH_data/ego-noise/mic array/*.wav", "kul": "SPCUP19_KU*/*.wav",
              "kumamoto": "SPCUP19_Kum*/data1.wav", "leads": "SPCUP19_LEADS*/data/*.wav", "cooee": "SPCUP19_Shout*/*.wav"}
    out = {s: [(pool.first_channel(p), None) for p in sorted(pool.DREGON.glob(g))] for s, g in layout.items()}
    out["salford"] = [(x, pool.closest_second(x)) for x in
                      map(data.load_audio, sorted((data.RAW / "salford").glob("Ed_*_F15_*_M5.wav")))]
    return {s: [(i16(x), c) for x, c in v if len(x) >= 5 * SR] for s, v in out.items()}


def cut(x, L):
    """Clips of L seconds starting every second; the last axis is time."""
    n = x.shape[-1] // SR - L + 1
    return np.stack([x[..., i * SR:(i + L) * SR] for i in range(n)], axis=-2)


def smooth(z, L):
    """Mean over 5 seconds of audio; entry j covers seconds j to j+4."""
    return np.lib.stride_tricks.sliding_window_view(z, WINDOWS[L], axis=-1).mean(-1)


def score(m, L, tau, streams, use):
    bg = np.concatenate([predict(m, cut(np.asarray(tau[i:i + 500]), L).reshape(-1, L * SR)).reshape(-1, 11 - L)
                         for i in range(0, len(tau), 500)])
    got = {"bg": bg}
    for s in use:
        for j, (x, _) in enumerate(streams[s]):
            got[f"{s}|{j}"] = predict(m, cut(x, L))
    return got


def main():
    OUT.mkdir(exist_ok=True)
    t, audio = data.load("pool")
    te, ta = data.load("extra")
    audio, ta = np.asarray(audio), np.asarray(ta)
    if not (OUT / "pool2.npy").exists():
        np.save(OUT / "extra2.npy", lengthen_extra(ta))
        np.save(OUT / "pool2.npy", lengthen_pool(t, audio))
    clips = {1: (audio, ta), 2: tuple(np.load(OUT / f"{n}2.npy", mmap_mode="r") for n in ("pool", "extra"))}
    tau, streams, fold = tau_audio(), drone_streams(), t.fold.to_numpy()
    pairs = list(itertools.combinations(range(5), 2))
    for seed, (p, q), L in itertools.product(SEEDS, pairs, (1, 2)):
        path = OUT / f"L{L}_{p}-{q}_s{seed}.npz"
        if path.exists():
            continue
        tr = np.flatnonzero((fold >= 0) & ~np.isin(fold, (p, q)))
        use = ~te.model.isin(extra.IN_SALFORD).to_numpy() if a.SALFORD in (p, q) else np.ones(len(te), bool)
        tt = pd.concat([t.iloc[tr], te[use]], ignore_index=True)
        x = np.concatenate([clips[L][0][tr], clips[L][1][use]])
        m = train(YamnetDetector(), x, tt.label.to_numpy(), ALL, epochs=a.PICK.epochs, lr=a.PICK.lr, seed=seed,
                  weights=a.source_weights(tt))
        np.savez(path, **score(m, L, tau, streams, [s for s in streams if pool.SOURCE_FOLD[s] in (p, q)]))
        del m
        torch.cuda.empty_cache()
        print("done", path.stem, flush=True)

    # caught[target][label][source] = one value per (pair, group of seeds)
    out = {}
    for target, group in itertools.product(a.PER_HOUR, ("average of 3", "one copy")):
        tab = {}
        for L in (1, 2):
            got = {s: [] for s in streams}
            for p, q in pairs:
                z = [np.load(OUT / f"L{L}_{p}-{q}_s{s}.npz") for s in SEEDS]
                for members in ([z] if group == "average of 3" else [[v] for v in z]):
                    mean = lambda k: np.mean([v[k] for v in members], 0)  # noqa: E731,B023
                    thr = a.threshold(smooth(mean("bg"), L), target)
                    for s in streams:
                        if pool.SOURCE_FOLD[s] not in (p, q):
                            continue
                        hit = []
                        for j, (_, c) in enumerate(streams[s]):
                            on = smooth(mean(f"{s}|{j}"), L) >= thr
                            end = np.arange(len(on)) + 4
                            hit.append(on if c is None else on[np.abs(end + 0.5 - c) <= 6.6])
                        got[s].append(float(np.concatenate(hit).mean()))
            tab[L] = {s: float(np.mean(v)) for s, v in got.items()}
        means = {L: float(np.mean(list(v.values()))) for L, v in tab.items()}
        gain = means[2] - means[1]
        # The choice for a hidden fold may only use the other folds' drones.
        by_fold = {k: float(np.mean([tab[2][s] - tab[1][s] for s in streams if pool.SOURCE_FOLD[s] != k])) for k in range(5)}
        out[f"{target}/h, {group}"] = {"sources": {str(L): v for L, v in tab.items()}, "gain": gain, "gain_without_fold": by_fold}
        print(f"{target:2d}/h {group:13s} 1 s {means[1]:.3f}  2 s {means[2]:.3f}  gain {gain:+.3f}   "
              + "  ".join(f"{s} {tab[1][s]:.2f}>{tab[2][s]:.2f}" for s in streams), flush=True)
    out["go"] = out["3/h, average of 3"]["gain"] >= 0.03
    print("train the full 2 s version:", out["go"])
    (data.ROOT / "results" / "two_seconds.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
