"""Per-second scores of every trained small model on DDL, TAU, traffic, Flip
background and the near drones, for scripts/combine_rules.py. Cached.

Models: "live" (3 copies), "two" (3 two-second copies, scored on the last two
seconds), and the fold copies (3 each) of the live recipe, of "more" (simulated
distance) and of "hp" (rumble filter). None of them trained on DDL, TAU or
traffic; near drones are only scored by the fold that never heard them.
"""
import collections
import io
import sys
import zipfile
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402
import two_seconds as two  # noqa: E402

from ml_project import data, ddl, extra, pool  # noqa: E402
from ml_project.deploy import OnnxDetector, load_config  # noqa: E402

SR, CACHE = data.SR, data.PROCESSED / "combine_scores.pkl"
CFG = load_config(data.ROOT / "config" / "detector_v3.json")
P = data.PROCESSED


def folders(k):
    """{model: folders}; k is a fold, or None for the final models."""
    if k is None:
        return {"live": [data.ROOT / d for d in CFG["model_dirs"]], "two": [data.ROOT / f"models/drone_2s_s{s}" for s in range(3)]}
    return {"live": [a.folder(k, s) for s in range(3)], "two": [P / f"export_2s_fold{k}_s{s}" for s in range(3)],
            **{n: [P / f"export_far_{n}_fold{k}_s{s}" for s in range(3)] for n in ("more", "hp")}}


def score(x, k):
    """{model: one score per second}"""
    n, out = len(x) // SR, {}
    for name, fs in folders(k).items():
        L = 2 if name == "two" else 1
        z = np.mean([[d.logit(x[(i + 1 - L) * SR:(i + 1) * SR]) for i in range(L - 1, n)] for d in map(OnnxDetector, fs)], 0)
        out[name] = np.r_[z[:1], z] if L == 2 else z          # the first second has no pair yet
    return out


def all_folds(x):
    return {None: score(x, None), **{k: score(x, k) for k in range(5)}}


def ddl_run(g):
    x = []
    with zipfile.ZipFile(ddl.ZIP) as z:
        for f in g.file:
            x.append(sf.read(io.BytesIO(z.read(f)), dtype="float32", always_2d=True)[0][:, 0].copy())
    return all_folds(resample_poly(np.concatenate(x), 1, 6).astype(np.float32)), g.distance.to_numpy().reshape(-1, 10).mean(1), g.session.iloc[0], g.model.iloc[0]


def tau_place(items):
    x = []
    for p, n in items:
        with zipfile.ZipFile(p) as z:
            w, sr = sf.read(io.BytesIO(z.read(n)), dtype="float32", always_2d=True)
        x.append(librosa.resample(w[:, 0], orig_sr=sr, target_sr=SR)[:10 * SR])
    return all_folds(np.concatenate(x))


def road(paths):
    x = [pool.first_channel(p) for p in paths]
    return all_folds(np.concatenate([w[:len(w) // SR * SR] for w in x]))


def flip(path):
    with zipfile.ZipFile(data.RAW / "dji_flip" / extra.FLIP) as z:
        return all_folds(resample_poly(sf.read(io.BytesIO(z.read("dataset/" + path)), dtype="float32")[0], 1, 3).astype(np.float32))


def sources():
    """What to score, in the order main() uses: file groups for DDL, TAU, traffic and the Flip background."""
    runs = [g.iloc[:len(g) // 10 * 10] for g in ddl.runs(ddl.files()) if len(g) >= 50]
    place = collections.defaultdict(dict)
    for p in sorted((data.RAW / "tau_mobile").glob("*.audio.*.zip")):
        for n in zipfile.ZipFile(p).namelist():
            if n.endswith("-a.wav"):
                q = n.split("/")[-1].split("-")
                place[tuple(q[:3])][int(q[3])] = (p, n)
    by = collections.defaultdict(list)
    for p in sorted((data.RAW / "idmt_traffic" / "IDMT_Traffic" / "audio").glob("*.wav")):
        n = p.stem.split("_")
        by[n[1], "SE" if "SE" in n else "ME", p.stem[-3:]].append(p)
    with zipfile.ZipFile(data.RAW / "dji_flip" / extra.FLIP) as z:
        t = pd.read_csv(io.BytesIO(z.read("dataset/metadata/files.csv")))
    return {"ddl": sorted(runs, key=len, reverse=True), "tau": [[v[i] for i in sorted(v)] for v in place.values() if len(v) >= 3],
            "road": [v[i:i + 150] for v in by.values() for i in range(0, len(v), 150)],
            "flip": list(t[t.relative_path.str.contains("real_background") & (t.channel_index == 0)].relative_path)}


def main():
    par, items = Parallel(12), sources()
    f = {"ddl": ddl_run, "tau": tau_place, "road": road, "flip": flip}
    out = {n: par(delayed(f[n])(v) for v in items[n]) for n in f}
    out["near"] = [(s, pool.SOURCE_FOLD[s], c, z) for s, v in two.drone_streams().items()
                   for (x, c), z in zip(v, par(delayed(score)(x / np.float32(32768), pool.SOURCE_FOLD[s]) for x, _ in v))]
    pd.to_pickle(out, CACHE)


if __name__ == "__main__":
    main()
