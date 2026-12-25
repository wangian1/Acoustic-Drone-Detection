"""Turn the raw datasets into one table of 1-second windows plus their audio.

`session` is the strictest defensible grouping: windows that share it must
never be split between training and test. `naive_group` reproduces the weaker
EchoHawk grouping so the two can be compared.
"""
import functools
import re
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

SR = 16000
WORKERS = 6              # each scoring worker needs about 0.5 GB; 20 of them ran WSL (10 GB) out of memory
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

MIN_SECONDS = 0.5     # shorter fragments are dropped, not padded with silence
SILENCE_RMS = 1e-4    # digital silence says nothing about drones: dropped


def load_audio(path):
    """Mono float32 at 16 kHz."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return librosa.resample(x, orig_sr=sr, target_sr=SR) if sr != SR else x


def windows(x):
    """Yield (start_seconds, 16000 samples), non-overlapping.

    A final fragment of at least MIN_SECONDS is completed by mirroring it, so
    no window contains an artificial block of zeros. Shorter ones are dropped.
    """
    for i in range(0, len(x), SR):
        w = x[i:i + SR]
        if len(w) < MIN_SECONDS * SR:
            return
        if len(w) < SR:
            w = np.pad(w, (0, SR - len(w)), mode="reflect" if len(w) > SR / 2 else "symmetric")
        yield i / SR, w


def _links():
    """Grouping corrections measured by scripts/check_mixed.py and
    scripts/check_esc_duplicates.py.

    Returns ({freesound id: merged id}, {mixed recording: [merged ids]}).
    """
    res = ROOT / "results"
    if not (res / "esc_duplicates.csv").exists() or not (res / "mixed_matches.csv").exists():
        raise FileNotFoundError("run scripts/check_mixed.py and scripts/check_esc_duplicates.py first")
    parent = {}

    def find(a):
        while parent.get(a, a) != a:
            a = parent[a]
        return a
    for r in pd.read_csv(res / "esc_duplicates.csv", dtype=str).itertuples():
        a, b = sorted((find(r.src_a), find(r.src_b)))
        parent[b] = a
    merged = {a: find(a) for a in parent}
    mixed = {}
    for r in pd.read_csv(res / "mixed_matches.csv").itertuples():
        src = r.match.split(":")[1].split("-")[1]
        # mixed_N and mixed_membo_N share one background clip (57 of 57 pairs
        # where both were identified), so each fills gaps in the other.
        n = re.search(r"(\d+)-", r.mixed)[1]
        for k in (f"mixed_{n}-bebop", f"mixed_membo_{n}-membo"):
            mixed.setdefault(k, set()).add(f"esc:{merged.get(src, src)}")
    return merged, {k: sorted(v) for k, v in mixed.items()}


@functools.cache
def links():
    return _links()


def esc_group(src):
    return f"esc:{links()[0].get(str(src), src)}"


def dad_groups(stem, is_drone):
    """(session, naive_group, category) for a DroneAudioDataset file name.

    Consecutive drone files were found to be sample-continuous, i.e. slices of
    a few long recordings, so the numbered files are merged back together.
    `mixed_*` files are noise-augmented bebop/membo audio, so they are kept
    with the drone they came from.
    """
    if is_drone:
        naive = re.sub(r"_\d+_?$", "", stem)
        if stem.startswith("extra_membo"):
            return "dad:membo_extra", naive, "drone"
        return ("dad:bebop" if "bebop" in stem else "dad:membo"), naive, "drone"
    m = re.fullmatch(r"\d-(\d+)-[A-Z]-\d+(_\d+|\d)", stem)
    if m:  # a slice of an ESC-50 clip; the number is the Freesound recording
        return esc_group(m[1]), stem, "esc50"
    name = re.sub(r"[\d_]+$", "", stem) or stem
    return f"dad:{name}", stem, name


def noise_parents(stem):
    """Merged ESC-50 recordings mixed into a mixed_* drone file ('' if none)."""
    m = re.fullmatch(r"(mixed.*?-(?:bebop|membo))_\d+_", stem)
    return "|".join(links()[1].get(m[1], [])) if m else ""


def iter_dad():
    base = RAW / "DroneAudioDataset" / "Binary_Drone_Audio"
    for folder, label in (("yes_drone", 1), ("unknown", 0)):
        for p in sorted((base / folder).glob("*.wav")):
            session, naive, cat = dad_groups(p.stem, label == 1)
            yield p, label, "dad", session, naive, cat


def iter_esc():
    meta = pd.read_csv(RAW / "ESC-50" / "meta" / "esc50.csv")
    for r in meta.itertuples():
        yield (RAW / "ESC-50" / "audio" / r.filename, 0, "esc50",
               esc_group(r.src_file), Path(r.filename).stem, r.category)


def build(items):
    """Return (table, audio int16 array) for an iterable of source files."""
    rows, clips, seen, dropped = [], [], set(), {"silent": 0, "duplicate": 0, "short": 0,
                                                "excluded": 0}
    bad = ROOT / "results" / "excluded_clips.csv"     # from scripts/check_buried.py
    bad = set(pd.read_csv(bad).clip_id) if bad.exists() else set()
    for path, label, dataset, session, naive, cat in items:
        x, n = load_audio(path), 0
        for start, w in windows(x):
            n += 1
            if f"{dataset}:{Path(path).stem}@{start:g}" in bad:
                dropped["excluded"] += 1
                continue
            if w.std() < SILENCE_RMS:
                dropped["silent"] += 1
                continue
            q = np.clip(np.round(w * 32767), -32768, 32767).astype(np.int16)
            key = q.tobytes()
            if hash(key) in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(hash(key))
            rows.append(dict(
                clip_id=f"{dataset}:{Path(path).stem}@{start:g}",
                path=str(Path(path).relative_to(ROOT)), label=label, dataset=dataset,
                source_recording_id=Path(path).stem, session=session, naive_group=naive,
                noise_parents=noise_parents(Path(path).stem),
                category=cat, start=start, sample_rate=SR, duration_seconds=1.0))
            clips.append(q)
        dropped["short"] += n == 0
    return pd.DataFrame(rows), np.stack(clips), dropped


def save(name, table, audio):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_csv(PROCESSED / f"{name}.csv", index=False)
    np.save(PROCESSED / f"{name}.npy", audio)


def load(name):
    """Return (table, audio memory-map). Audio is int16; use `to_float`."""
    return (pd.read_csv(PROCESSED / f"{name}.csv", keep_default_na=False),
            np.load(PROCESSED / f"{name}.npy", mmap_mode="r"))


def to_float(clips):
    return np.asarray(clips, dtype=np.float32) / 32768.0
