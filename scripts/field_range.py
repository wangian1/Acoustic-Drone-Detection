"""Turn your own field recording into a detection-by-distance table.

    uv run python scripts/field_range.py flight.wav distances.csv

distances.csv has the columns start_s,end_s,distance_m, for example one row
per hover. Rows with an empty distance_m mean "no drone in the air" and give
the false-alarm rate. Uses the shipped model and threshold. Only fly where it
is legal, and keep the microphone settings the same for the whole session.
"""
import argparse
import collections

import pandas as pd

from ml_project import data
from ml_project.deploy import load_config, load_detector
from ml_project.pool import first_channel


def score(x, table, logit, threshold, average=1):
    """Each second fires on the mean of the last `average` scores of its row."""
    rows = []
    for r in table.itertuples():
        a, b = int(r.start_s * data.SR), min(int(r.end_s * data.SR), len(x))
        recent = collections.deque(maxlen=average)
        for i in range(a, b - data.SR + 1, data.SR):
            recent.append(logit(x[i:i + data.SR]))
            rows.append((r.distance_m, sum(recent) / len(recent) >= threshold))
    return pd.DataFrame(rows, columns=["distance_m", "fired"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording")
    p.add_argument("distances")
    a = p.parse_args()
    cfg = load_config(data.ROOT / "config" / "detector.json")
    det = load_detector(cfg, data.ROOT)
    s = score(first_channel(a.recording), pd.read_csv(a.distances), det.logit, cfg["threshold_logit"],
              cfg.get("average_seconds", 1))
    off = s[s.distance_m.isna()]
    print(s.dropna().groupby("distance_m").fired.agg(seconds="size", detected="mean").round(3).to_string())
    if len(off):
        print(f"no drone: {off.fired.mean():.1%} false alarms over {len(off)} s")


if __name__ == "__main__":
    main()
