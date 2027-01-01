"""Which way is the drone? From the tiny time differences between microphones.

Sound reaches the nearer microphone first: with 15 cm between two microphones
the difference is at most 0.44 ms, so it has to be read from the sound waves
themselves, not from the once-a-second detections. For each possible direction,
the expected differences are undone and the microphones added up; the direction
where they agree best wins (SRP-PHAT, which combines the time differences of
all pairs). All microphones must share one clock, i.e. be one device.

One small array gives a direction, not a distance or position. It points at the
loudest sound around, drone or not, so it is only worth reading during an alert.

Array file (JSON), for `ml_project.live --array`:
    {"mics": [[x, y, z], ...],     metres; x forward, y left, z up
     "heading": 0,                 compass direction in which x points (0: angles count from "forward")
     "channels": [0, 1, 2, 3],     which device channels these are, if not simply the first ones
     "pairs": [[0, 1], [2, 3]]}    compare only these microphones (places in the "mics" list), if not all with
                                   all: for a device that records pairs in step, but not one pair with another
The detector itself listens to the first microphone in the list.
"""
import json
from pathlib import Path

import numpy as np

BAND = (200, 7500)                         # Hz, chosen in scripts/direction_test.py
SOUND = 343.0                              # metres per second at 20 C; 0.6 less per degree colder


class Finder:
    """mics: (n, 3) positions in metres, x forward, y left, z up. Angles run anticlockwise from x."""

    def __init__(self, mics, sr, band=BAND, frame=1024, step=2, elevations=(0, 15, 30, 45, 60, 75), pairs=None):
        self.mics, self.sr, self.frame = np.asarray(mics, float), sr, frame
        self.mics = self.mics - self.mics.mean(0)
        if self.mics.ndim != 2 or self.mics.shape[1] != 3 or len(self.mics) < 3 or np.linalg.matrix_rank(self.mics[:, :2], tol=1e-3) < 2:
            raise ValueError("need at least 3 microphones, [x, y, z] each, not all on one line seen from above")
        self.pairs = None if pairs is None else [tuple(p) for p in pairs]
        if self.pairs is not None:
            if any(len(p) != 2 or p[0] == p[1] or not all(0 <= i < len(self.mics) for i in p) for p in self.pairs):
                raise ValueError("pairs: need two different places in the list of microphones each")
            if len(self.pairs) < 2 or np.linalg.matrix_rank([self.mics[i, :2] - self.mics[j, :2] for i, j in self.pairs], tol=1e-3) < 2:
                raise ValueError("need at least 2 pairs that do not point the same way")
        f = np.fft.rfftfreq(frame, 1 / sr)
        self.bins = np.flatnonzero((f >= band[0]) & (f <= min(band[1], sr / 2)))
        self.azimuths, self.elevations = np.arange(0, 360, step), np.asarray(elevations)
        a, e = np.radians(self.azimuths)[:, None], np.radians(self.elevations)[None]
        u = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.broadcast_to(np.sin(e), (len(a), e.shape[1]))], -1).reshape(-1, 3)
        early = u @ self.mics.T / SOUND                                   # seconds before the array's centre
        # (bins, directions, mics): undoes those differences
        self.steer = np.exp(-2j * np.pi * f[self.bins][:, None, None] * early[None]).astype(np.complex64)
        if self.pairs:                      # (pairs, directions, bins)
            self.turn = np.stack([(self.steer[:, :, i] * self.steer[:, :, j].conj()).T for i, j in self.pairs])
        self.window = np.hanning(frame).astype(np.float32)

    def map(self, x):
        """Agreement for every (azimuth, elevation): 1 = all microphones agree perfectly, about 0 = unrelated noise."""
        n, m = self.frame, len(self.mics)
        x = np.asarray(x, np.float32)
        if x.ndim != 2 or x.shape[1] != m or len(x) < n:
            raise ValueError(f"need at least {n} samples of {m} channels")
        s = np.stack([x[i:i + n] * self.window[:, None] for i in range(0, len(x) - n + 1, n // 2)])
        X = np.fft.rfft(s, axis=1)[:, self.bins]                          # (frames, bins, mics)
        if self.pairs:
            C = np.stack([(X[:, :, i] * X[:, :, j].conj()).mean(0) for i, j in self.pairs])
            C = (C / np.maximum(np.abs(C), 1e-20)).astype(np.complex64)
            return np.einsum("pdf,pf->d", self.turn, C).real.reshape(len(self.azimuths), -1) / (len(self.bins) * len(self.pairs))
        C = np.einsum("tfi,tfj->fij", X, X.conj())                       # averaged over the clip, then whitened
        C = C / np.maximum(np.abs(C), 1e-20)
        p = np.einsum("fdi,fij,fdj->d", self.steer, C.astype(np.complex64), self.steer.conj(), optimize=True).real / len(self.bins)
        return ((p - m) / (m * (m - 1))).reshape(len(self.azimuths), -1)

    def __call__(self, x):
        """(azimuth in degrees, elevation in degrees, agreement) of the strongest direction."""
        return self.best(self.map(x))

    def best(self, p):
        i, j = np.unravel_index(p.argmax(), p.shape)
        return float(self.azimuths[i]), float(self.elevations[j]), float(p[i, j])


def gap(a, b):
    """Signed smallest angle from b to a, in degrees."""
    return (np.asarray(a) - b + 180) % 360 - 180


class Compass:
    """The last second of all channels, and the direction of its strongest sound."""

    def __init__(self, mics, sr, heading=0.0, channels=None, **kw):
        self.finder, self.heading, self.sr = Finder(mics, sr, **kw), heading, sr
        self.channels = list(range(len(mics))) if channels is None else list(channels)
        if len(self.channels) != len(mics) or len(set(self.channels)) != len(mics):
            raise ValueError("array file: need one different channel number per microphone")
        self.buf = np.zeros((0, len(mics)), np.float32)

    def push(self, x):
        self.buf = np.concatenate([self.buf, np.asarray(x, np.float32)[:, self.channels]])[-self.sr:]

    def bearing(self):
        """(degrees clockwise from north, or from forward if heading is 0; agreement 0-1), or None before a second of sound."""
        x = self.buf                       # taken once: audio arrives on another thread
        if len(x) < self.sr:
            return None
        a, _, p = self.finder(x)
        return (self.heading - a) % 360, p


def load_array(path, sr):
    q = json.loads(Path(path).read_text())
    return Compass(q["mics"], sr, q.get("heading", 0.0), q.get("channels"), pairs=q.get("pairs"))
