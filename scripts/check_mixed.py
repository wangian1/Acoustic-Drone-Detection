"""Do DroneAudioDataset's mixed_* drone files contain ESC-50 sounds?

Each mixed recording (five consecutive 1 s files) is matched against every
ESC-50 clip, every other DroneAudioDataset background and every clean drone
recording, by whitened cross-correlation: a shared waveform gives one sharp
peak even when it is quiet. Time-reversed references have the same spectrum
but cannot truly match, so they show how high chance peaks go.
"""
import collections
import re

import numpy as np
import pandas as pd
import torch

from ml_project.data import RAW, ROOT, load_audio

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N = 1 << 18


def whiten(x):
    X = torch.fft.rfft(torch.as_tensor(np.stack(x), device=DEV), n=N)
    return X / (X.abs() + 1e-3 * X.abs().amax(-1, keepdim=True) + 1e-12)


def fixed(x, n=6 * 16000):
    return np.pad(x[:n], (0, max(0, n - len(x))))


def main():
    base = RAW / "DroneAudioDataset" / "Binary_Drone_Audio"
    parts = collections.defaultdict(list)
    for p in base.glob("yes_drone/*.wav"):
        m = re.fullmatch(r"(.+?-(?:bebop|membo))_(\d+)_", p.stem)
        if m:
            parts[m[1]].append((int(m[2]), p))
    recs = {k: np.concatenate([load_audio(p) for _, p in sorted(v)]) for k, v in parts.items()}
    mixed = sorted(k for k in recs if k.startswith("mixed"))
    refs = {f"esc:{p.stem}": p for p in sorted((RAW / "ESC-50" / "audio").glob("*.wav"))}
    refs |= {f"dad:{p.stem}": p for p in sorted(base.glob("unknown/*.wav"))
             if not re.match(r"\d-\d+-", p.stem) and not p.stem.startswith("silence")}
    names, audio = list(refs), [load_audio(p) for p in refs.values()]
    clean = [k for k in recs if not k.startswith("mixed")]
    names += [f"drone:{k}" for k in clean]
    audio += [recs[k] for k in clean]
    ok = [i for i, a in enumerate(audio) if a.std() > 1e-4]
    names, audio = [names[i] for i in ok], [audio[i] for i in ok]
    M = whiten([fixed(recs[k]) for k in mixed])
    best = {d: torch.zeros(len(mixed), len(names)) for d in ("forward", "reversed")}
    for i in range(0, len(names), 64):
        for d in best:
            R = whiten([fixed(a if d == "forward" else a[::-1].copy()) for a in audio[i:i + 64]])
            for j in range(len(mixed)):
                c = torch.fft.irfft(M[j] * R.conj(), n=N)
                best[d][j, i:i + 64] = (c.abs().amax(-1) / c.std(-1)).cpu()
    f, r = best["forward"].numpy(), best["reversed"].numpy()
    limit = r.max()
    print(f"{len(mixed)} mixed recordings x {len(names)} references; highest chance peak {limit:.1f}")
    rows = []
    for j, k in enumerate(mixed):
        for i in np.argsort(-f[j])[:5]:
            if f[j, i] > 1.2 * limit:
                rows.append(dict(mixed=k, match=names[i], peak=round(float(f[j, i]), 1)))
    t = pd.DataFrame(rows, columns=["mixed", "match", "peak"])
    t.to_csv(ROOT / "results" / "mixed_matches.csv", index=False)
    t["kind"] = t.match.str.split(":").str[0]
    print(t.groupby("kind").agg(matches=("mixed", "size"), mixed_recordings=("mixed", "nunique"),
                                references=("match", "nunique"), min_peak=("peak", "min"), median_peak=("peak", "median")))
    print("recordings with no match:", len(set(mixed) - set(t.mixed)), sorted(set(mixed) - set(t.mixed))[:20])
    print(t.head(24).to_string())


if __name__ == "__main__":
    main()
