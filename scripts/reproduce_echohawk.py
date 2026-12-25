"""Rerun EchoHawk's own random-forest protocol, then remove its flaws one by one.

Needs data/reference/echohawk (github.com/shulm/echohawk, MIT, commit 60422ee).
Every row uses EchoHawk's features, model and 70/30 grouped split code.
"""
import json
import sys

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from ml_project.data import RAW, ROOT, dad_groups
from ml_project.metrics import evaluate, summarize

sys.path.insert(0, str(ROOT / "data" / "reference" / "echohawk"))
from echohawk import features, models  # noqa: E402
from echohawk.data_io import load_drone_audio_dataset  # noqa: E402


def main():
    root = RAW / "DroneAudioDataset"
    X, y, g, fs = load_drone_audio_dataset(root)
    # Rebuild, in the loader's order, the file name behind each clip.
    names = []
    for lab, folder in ((0, "unknown"), (1, "yes_drone")):
        names += [(p.stem, lab) for p in sorted((root / "Binary_Drone_Audio" / folder).rglob("*.wav"))]
    import soundfile as sf
    stems = []
    for stem, lab in names:
        folder = "yes_drone" if lab else "unknown"
        n = sf.info(root / "Binary_Drone_Audio" / folder / f"{stem}.wav").frames
        stems += [(stem, lab, min(16000, n - i)) for i in range(0, max(n, 1), 16000)]
    assert len(stems) == len(X)
    strict = np.array([dad_groups(s, l == 1)[0] for s, l, _ in stems])
    real = np.array([k for _, _, k in stems]) >= 8000
    loud = np.array([np.std(x) for x in X]) >= 1e-4
    F = np.vstack(Parallel(-1)(delayed(features.feature_vector)(x, fs) for x in X))
    print(f"{len(X)} clips, {y.sum()} drone, {len(set(g))} published groups; "
          f"{(~real).sum()} clips have <0.5 s of audio, {(~loud).sum()} are silent")

    rows = {}

    def run(name, split, groups, keep):
        idx = np.flatnonzero(keep)
        folds = []
        for tr, te in split.split(F[idx], y[idx], None if groups is None else groups[idx]):
            tr, te = idx[tr], idx[te]
            m = models.build_baseline("rf").fit(F[tr], y[tr])
            if y[te].min() != y[te].max() and y[tr].min() != y[tr].max():
                folds.append(evaluate(y[te], m.predict_proba(F[te])[:, 1], verbose=False))
        print(f"\n{name}  ({len(idx)} clips, {len(folds)} splits)")
        rows[name] = summarize(folds)

    every = np.ones(len(X), bool)
    ok = real & loud
    gss = GroupShuffleSplit(10, test_size=0.3, random_state=0)
    run("published code, seed 0", GroupShuffleSplit(1, test_size=0.3, random_state=0), g, every)
    run("published grouping, 10 splits", gss, g, every)
    run("random split, 10 splits", ShuffleSplit(10, test_size=0.3, random_state=0), None, every)
    run("fragments and silence removed, published grouping", gss, g, ok)
    run("fragments and silence removed, random split",
        ShuffleSplit(10, test_size=0.3, random_state=0), None, ok)

    # Strict: hold out one drone recording family plus 1/3 of background sources.
    class LeaveFamilyOut:
        def split(self, F_, y_, groups):
            drone = np.unique(groups[y_ == 1])
            back = np.random.default_rng(0).permutation(np.unique(groups[y_ == 0]))
            for i, d in enumerate(drone):
                te = (groups == d) | np.isin(groups, back[i::len(drone)])
                yield np.flatnonzero(~te), np.flatnonzero(te)
    run("fragments and silence removed, strict grouping", LeaveFamilyOut(), strict, ok)
    (ROOT / "results" / "echohawk_reproduction.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
