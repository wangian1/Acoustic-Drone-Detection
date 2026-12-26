"""Turn your own field recording into a detection-by-distance table.

    uv run python scripts/field_range.py flight.wav distances.csv

distances.csv has the columns start_s,end_s,distance_m, for example one row
per hover. Rows with an empty distance_m mean "no drone in the air" and give
the false-alarm rate. Uses the live model, threshold and alert rule. Only fly where it
is legal, and keep the microphone settings the same for the whole session.
"""
import argparse

import pandas as pd

from ml_project import data
from ml_project.deploy import load_config, load_detector
from ml_project.live import Detector
from ml_project.pool import first_channel


def score(x, table, new_detector):
    """Is the detector in alert, second by second? Every row starts with a fresh detector."""
    rows = []
    for r in table.itertuples():
        a, b, det = int(r.start_s * data.SR), min(int(r.end_s * data.SR), len(x)), new_detector()
        for i in range(a, b - data.SR + 1, data.SR):
            det.push(x[i:i + data.SR])
            if q := det.check():
                rows.append((r.distance_m, bool(q["alert"])))
    return pd.DataFrame(rows, columns=["distance_m", "fired"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording")
    p.add_argument("distances")
    a = p.parse_args()
    cfg = load_config(data.ROOT / "config" / "detector.json")
    logit = load_detector(cfg, data.ROOT).logit
    s = score(first_channel(a.recording), pd.read_csv(a.distances), lambda: Detector(cfg, score=logit))
    off = s[s.distance_m.isna()]
    print(s.dropna().groupby("distance_m").fired.agg(seconds="size", detected="mean").round(3).to_string())
    if len(off):
        print(f"no drone: {off.fired.mean():.1%} false alarms over {len(off)} s")


if __name__ == "__main__":
    main()
