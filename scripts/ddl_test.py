"""Does training on real distant drones (DDL) help at distance?

The live recipe, trained again on every fold with 5,500 seconds of DDL added
(src/ml_project/ddl.py). DDL clips learn from their label only: the teacher
calls about 90% of those at 100-150 m "not a drone". Nothing else changes.

Pass marks, fixed before training, for the average of 3 seeds against the live
recipe's average of 3 (the same as in far_tune.py): Salford at 50-100 m up by
at least 0.10, traffic false alarms not up, mean Pd at 1% FA down at most 0.03.

Risk: DDL has no drone-free audio, so its microphone and field could become a
clue for "drone". Traffic and the hidden sources would show part of that harm.
Salford's flights have served two earlier tests, so a narrow pass is weak
evidence. Berne is not looked at here; it is the final test.

RESULT: all marks passed, but the gain was FALSE. Detection rose with distance
(97% at 150-250 m) because the models learned that wind rumble means "drone".
With sound below 60 Hz removed, Salford at 50-100 m fell from 82% to 30%, the
same as the live recipe (32%). Not used. See rumble_test.py for the next try.

    ddl_test.py train FOLD SEED | final      (scripts/ddl_test.sh runs it all)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import average_small as a  # noqa: E402
import far_tune as g  # noqa: E402

from ml_project import data, extra  # noqa: E402
from ml_project.augment import ALL  # noqa: E402
from ml_project.deploy import export, highpass  # noqa: E402
from ml_project.models import YamnetDetector, train  # noqa: E402

NAME = "ddl"


def fit(k, s, epochs=None, name=NAME, use_ddl=True, cut=0):
    out = g.folder(name, k, s)
    if (out / "model.pt").exists():
        return
    t, audio = data.load("pool")
    te, ta = data.load("extra")
    td, da = data.load("ddl")
    if not use_ddl:
        td, da = td[:0], da[:0]
    fold = t.fold.to_numpy()
    tr = np.flatnonzero((fold >= 0) & (fold != k))
    use = ~te.model.isin(extra.IN_SALFORD).to_numpy() if k == a.SALFORD else np.ones(len(te), bool)
    tt = pd.concat([t.iloc[tr], te[use], td], ignore_index=True)
    x = np.concatenate([np.asarray(audio)[tr], np.asarray(ta)[use], np.asarray(da)])
    y, ddl = tt.label.to_numpy(), tt.source.str.startswith("ddl_").to_numpy()
    tag = "no_salford_models" if k == a.SALFORD else "all"
    teacher = a.Teachers([data.PROCESSED / "extra_runs" / f"{tag}_{k}_s{q}.pt" for q in range(3)])
    raw_x, x = x, x if not cut else np.concatenate(      # remove rumble from every clip, drone or not
        [np.clip(np.round(highpass(x[i:i + 500], cut)), -32768, 32767).astype(np.int16) for i in range(0, len(x), 500)])
    m = train(YamnetDetector(), x, y, ALL, epochs=epochs or a.PICK.epochs, lr=a.PICK.lr, seed=s, weights=a.source_weights(tt),
              teacher=teacher, hard=ddl, log=lambda q: print(q, flush=True))
    if epochs:
        return
    rng = np.random.default_rng(0)
    export(m, out, raw_x[np.r_[rng.choice(np.flatnonzero(y == 1), 100), rng.choice(np.flatnonzero(y == 0), 100)]], cut)
    torch.save(m.state_dict(), out / "model.pt")              # written last: marks the model as finished
    print("trained", out.name, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        fit(*map(int, sys.argv[2:]))         # a third number means a trial run of that many epochs
    else:
        g.RESULT = data.ROOT / "results" / "ddl_test.json"
        g.final(NAME)
