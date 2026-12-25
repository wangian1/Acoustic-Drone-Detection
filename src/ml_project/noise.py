"""Extra non-drone sounds for training: FSD50K and TAU Urban Mobile.

FSD50K supplies engines, tools, vehicles and other sounds that fool the
detector; TAU Mobile supplies street scenes from several different devices.
FSD50K and ESC-50 both come from Freesound, so every clip whose Freesound id
is in ESC-50 is skipped, as is anything whose own text mentions a drone.

    uv run python -m ml_project.noise
"""
import collections
import io
import json
import re
import struct
import zipfile
import zlib

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

from . import data
from .data import RAW, SR

FSD, TAU = RAW / "fsd50k", RAW / "tau_mobile"
HARD = {"Engine", "Engine_starting", "Idling", "Accelerating_and_revving_and_vroom", "Motorcycle", "Car",
        "Car_passing_by", "Race_car_and_auto_racing", "Truck", "Bus", "Traffic_noise_and_roadway_noise",
        "Boat_and_Water_vehicle", "Aircraft", "Fixed-wing_aircraft_and_airplane", "Rail_transport", "Train",
        "Subway_and_metro_and_underground", "Power_tool", "Drill", "Sawing", "Tools", "Mechanical_fan",
        "Microwave_oven", "Buzz", "Insect", "Cricket", "Wind", "Rain",
        "Thunderstorm", "Crackle", "Fire", "Vehicle", "Motor_vehicle_(road)"}
DRONE = re.compile(r"\bdrones?\b|quad-?\s?copter|multi-?\s?rotor|\buavs?\b|\bdji\b|phantom\s?\d|\bfpv\b", re.I)
N_HARD, N_OTHER, N_TAU = 2500, 1000, 2500


class SplitZip:
    """Read members of a zip split into .z01, .z02, ..., .zip."""

    def __init__(self, stem):
        n = len(list(stem.parent.glob(stem.name + ".z[0-9][0-9]")))
        self.parts = [stem.with_name(f"{stem.name}.z{i + 1:02d}") for i in range(n)] + [stem.with_name(stem.name + ".zip")]
        self.sizes = [p.stat().st_size for p in self.parts]
        self.info = self._index()

    def _index(self):
        """Python's zipfile refuses split archives, so read the file list here."""
        tail = self._bytes(len(self.parts) - 1, max(0, self.sizes[-1] - 70000), min(70000, self.sizes[-1]))
        if (k := tail.rfind(b"PK\x06\x06")) >= 0:                          # zip64 end record
            disk, (size, pos) = struct.unpack("<I", tail[k + 20:k + 24])[0], struct.unpack("<QQ", tail[k + 40:k + 56])
        else:
            k = tail.rfind(b"PK\x05\x06")
            disk, (size, pos) = struct.unpack("<H", tail[k + 6:k + 8])[0], struct.unpack("<II", tail[k + 12:k + 20])
        d, out, k = self._bytes(disk, pos, size), {}, 0
        while k < len(d):
            assert d[k:k + 4] == b"PK\x01\x02"
            method, = struct.unpack("<H", d[k + 10:k + 12])
            crc, packed = struct.unpack("<II", d[k + 16:k + 24])
            n, m, c, part = struct.unpack("<HHHH", d[k + 28:k + 36])
            start, = struct.unpack("<I", d[k + 42:k + 46])
            assert 0xFFFFFFFF not in (packed, start) and part != 0xFFFF     # would need zip64 fields
            out[d[k + 46:k + 46 + n].decode()] = (part, start, packed, method, crc)
            k += 46 + n + m + c
        return out

    def _bytes(self, disk, pos, n):
        out = b""
        while n:
            if pos >= self.sizes[disk]:
                pos, disk = pos - self.sizes[disk], disk + 1
                continue
            with open(self.parts[disk], "rb") as f:
                f.seek(pos)
                b = f.read(n)
            out, pos, n = out + b, pos + len(b), n - len(b)
        return out

    def read(self, name):
        part, start, packed, method, crc = self.info[name]
        h = self._bytes(part, start, 30)
        assert h[:4] == b"PK\x03\x04", name
        a, b = struct.unpack("<HH", h[26:30])
        raw = self._bytes(part, start + 30 + a + b, packed)
        x = raw if method == 0 else zlib.decompress(raw, -15)
        assert zlib.crc32(x) == crc, name
        return x


def loud_second(raw, rng):
    """A random window among the louder half, so quiet tails are not picked."""
    x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    x = librosa.resample(x[:, 0], orig_sr=sr, target_sr=SR)
    w = [c for _, c in data.windows(x) if c.std() >= data.SILENCE_RMS]
    if not w:
        return None
    w.sort(key=lambda c: -c.std())
    return w[rng.integers((len(w) + 1) // 2)]


def fsd_choice(rng):
    """[(freesound id, category)] with hard sounds first, ESC-50 and drones removed."""
    with zipfile.ZipFile(FSD / "FSD50K.ground_truth.zip") as z:
        t = pd.read_csv(io.BytesIO(z.read("FSD50K.ground_truth/dev.csv")))
    with zipfile.ZipFile(FSD / "FSD50K.metadata.zip") as z:
        info = json.loads(z.read("FSD50K.metadata/dev_clips_info_FSD50K.json"))
    esc = set(pd.read_csv(RAW / "ESC-50" / "meta" / "esc50.csv").src_file.astype(str))
    text = {k: " ".join([v["title"], v["description"], *v["tags"]]) for k, v in info.items()}
    names = t.fname.astype(str)
    t = t[~names.isin(esc) & ~names.map(lambda k: bool(DRONE.search(text[k])))]
    hard = t.labels.map(lambda s: next((c for c in s.split(",") if c in HARD), None))
    a = t[hard.notna()].assign(cat=hard.dropna())
    b = t[hard.isna()].assign(cat="other")
    pick = lambda d, n: d.iloc[rng.permutation(len(d))[:n]]  # noqa: E731
    d = pd.concat([pick(a, N_HARD), pick(b, N_OTHER)])
    return list(zip(d.fname.astype(str), d.cat))


def tau_choice(rng):
    """Scene clips spread evenly over the recording devices."""
    by = collections.defaultdict(list)
    for p in sorted(TAU.glob("*.audio.*.zip")):
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.endswith(".wav"):
                    by[n[:-4].split("-")[-1]].append((p, n))
    return [v[i] for v in by.values() for i in rng.permutation(len(v))[:N_TAU // len(by) + 1]]


def build(seed=0):
    rng = np.random.default_rng(seed)
    rows, clips = [], []

    def add(source, rec, cat, w):
        if w is not None:
            clips.append(np.clip(np.round(w * 32767), -32768, 32767).astype(np.int16))
            rows.append(dict(source=source, recording=rec, category=cat, label=0, model="", height=np.nan,
                             distance=np.nan, window=0, fold=-3))

    z = SplitZip(FSD / "FSD50K.dev_audio")
    for k, cat in fsd_choice(rng):
        add("fsd50k", f"fsd50k:{k}", cat, loud_second(z.read(f"FSD50K.dev_audio/{k}.wav"), rng))
    zips = {}
    for p, n in tau_choice(rng):
        zips.setdefault(p, zipfile.ZipFile(p))
        stem = n.split("/")[-1][:-4]
        add("tau", f"tau:{stem}", f"{stem.split('-')[0]}, device {stem.split('-')[-1]}", loud_second(zips[p].read(n), rng))
    t = pd.DataFrame(rows)
    data.save("noise", t, np.stack(clips))
    return t


if __name__ == "__main__":
    t = build()
    print(t.groupby(["source", "category"]).size().to_string())
    print(t.groupby("source").size())
