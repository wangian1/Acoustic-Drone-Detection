"""How much of each mixed_* clip is the added background sound?

The matched ESC-50 clip is aligned to the mixed recording, and for each second
the share of energy it explains (squared correlation) is measured.
"""
import collections
import csv
import re

import numpy as np
import pandas as pd

from ml_project import data

N = 1 << 18


def main():
    base = data.RAW / "DroneAudioDataset" / "Binary_Drone_Audio" / "yes_drone"
    m = pd.read_csv(data.ROOT / "results" / "mixed_matches.csv").sort_values("peak", ascending=False)
    match = collections.defaultdict(list)
    for r in m.itertuples():
        n = re.search(r"(\d+)-", r.mixed)[1]
        for k in (f"mixed_{n}-bebop", f"mixed_membo_{n}-membo"):
            match[k].append(r.match.split(":")[1])
    rows = []
    for rec, refs in match.items():
        parts = sorted(base.glob(f"{rec}_*_.wav"))
        x = [data.load_audio(p) for p in parts]
        full = np.concatenate(x)
        ref = data.load_audio(data.RAW / "ESC-50" / "audio" / f"{refs[0]}.wav")
        A, B = np.fft.rfft(full, N), np.fft.rfft(ref, N)
        W = np.fft.irfft(A * B.conj() / (np.abs(A) * np.abs(B) + 1e-9), N)
        lag = int(np.abs(W).argmax())
        lag -= N if lag > N // 2 else 0
        al = np.zeros(len(full))
        i0, i1 = max(0, lag), min(len(full), lag + len(ref))
        al[i0:i1] = ref[i0 - lag:i1 - lag]
        pos = 0
        for p, w in zip(parts, x):
            u, v = w[:data.SR], al[pos:pos + data.SR]
            pos += len(w)
            v = v[:len(u)]
            share = float((u @ v) ** 2 / ((u @ u) * (v @ v) + 1e-12)) if v.std() > 1e-6 else 0.0
            rows.append((f"dad:{p.stem}@0", refs[0], round(share, 3), round(float(u.std()), 4)))
    r = pd.DataFrame(rows, columns=["clip_id", "background", "background_share", "rms"])
    r.to_csv(data.ROOT / "results" / "mixed_background_share.csv", index=False)
    print(r.background_share.describe().round(3).to_string())
    for f in ("listening_mixed/answer_key.csv", "listening/notes.csv"):
        for k in csv.DictReader(open(data.ROOT / "data" / f)):
            q = r[r.clip_id == k["clip_id"]]
            if len(q):
                print(k["file"], k["clip_id"], k.get("background_mixed_in", ""), q.background_share.iloc[0])
    # Drop what a listener rejected, equally buried seconds of the same
    # recording, and clips more buried than any the listener could still hear.
    rejected = {}
    for f, col, bad in (("listening", "sounds_right(y/n)", "n"),
                             ("listening_mixed", "hear_a_drone(y/n/unsure)", "n")):
        d = data.ROOT / "data" / f
        names = {k["file"]: k["clip_id"] for k in csv.DictReader(open(
            d / ("answer_key.csv" if f == "listening_mixed" else "notes.csv")))}
        for k in csv.DictReader(open(d / "notes.csv")):
            if k[col] == bad:
                rejected[names[k["file"]]] = k["comment"]
    out = {c: f"listener: {why}" for c, why in rejected.items()}
    share, rec = r.set_index("clip_id").background_share, r.clip_id.str.replace(r"_\d+_@0$", "", regex=True)
    for c in rejected:
        for q in r.clip_id[(rec == re.sub(r"_\d+_@0$", "", c)) & (r.background_share >= share[c])]:
            out.setdefault(q, "same recording, at least as buried as a rejected clip")
    for q in r.clip_id[r.background_share > 0.99]:
        out.setdefault(q, "over 99% background")
    ex = pd.DataFrame(sorted(out.items()), columns=["clip_id", "reason"])
    ex.to_csv(data.ROOT / "results" / "excluded_clips.csv", index=False)
    print(len(ex), "clips excluded:", collections.Counter(ex.reason))
    print({c: int((r.background_share > c).sum()) for c in (.3, .5, .6, .7, .8, .9, .95)}, "of", len(r))


if __name__ == "__main__":
    main()
