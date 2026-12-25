import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from field_range import score  # noqa: E402


def test_scores_each_labelled_second():
    x = np.r_[np.ones(3 * 16000), np.zeros(4 * 16000)]
    t = pd.DataFrame({"start_s": [0, 3], "end_s": [3, 9], "distance_m": [10, np.nan]})
    s = score(x, t, lambda w: w.mean(), 0.5)
    assert s[s.distance_m == 10].fired.tolist() == [True] * 3
    assert s[s.distance_m.isna()].fired.tolist() == [False] * 4   # stops at the end of the file
