import json

import numpy as np
import pytest
import soundfile as sf

from ml_project import live
from ml_project.direction import Compass, Finder, gap, load_array

SQUARE = json.loads((live.ROOT / "config" / "array_example.json").read_text())["mics"]


def arriving(azimuth, elevation, mics=SQUARE, seconds=1, sr=16000, noise=0.3):
    """Noise from far away in this direction, plus each microphone's own noise."""
    rng, n = np.random.default_rng(0), seconds * sr
    a, e = np.radians(azimuth), np.radians(elevation)
    u = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    X, f = np.fft.rfft(rng.normal(size=n)), np.fft.rfftfreq(n, 1 / sr)
    x = np.stack([np.fft.irfft(X * np.exp(2j * np.pi * f * (np.array(p) @ u) / 343), n) for p in mics], 1)
    return (0.05 * (x + noise * rng.normal(size=x.shape))).astype(np.float32)


@pytest.mark.parametrize("azimuth,elevation", [(0, 0), (90, 15), (200, 30), (333, 45)])
def test_finds_direction(azimuth, elevation):
    a, e, p = Finder(SQUARE, 16000)(arriving(azimuth, elevation))
    assert abs(gap(a, azimuth)) <= 3 and abs(e - elevation) <= 15 and p > 0.5


def test_unrelated_noise_does_not_agree():
    x = np.random.default_rng(1).normal(size=(16000, 4))
    assert Finder(SQUARE, 16000)(x)[2] < 0.1


def test_bearing_is_clockwise_and_uses_channels():
    c = Compass(SQUARE, 16000, heading=90, channels=[2, 3, 4, 5])           # x points east
    x = np.zeros((16000, 6), np.float32)
    x[:, 2:] = arriving(90, 0)                                              # from the left, so north
    assert c.bearing() is None
    for i in range(0, 16000, 1600):
        c.push(x[i:i + 1600])
    assert abs(gap(c.bearing()[0], 0)) <= 3


def test_refuses_microphones_on_a_line():
    with pytest.raises(ValueError):
        Finder([[0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]], 16000)


def test_live_shows_direction_only_in_alert(tmp_path):
    sf.write(tmp_path / "x.wav", arriving(270, 10, seconds=4), 16000)
    z, got = iter([-9, 9, 9, -9]), []
    det = live.Detector(dict(threshold_logit=0.0, k=1, n=1), score=lambda x: next(z), log_dir=tmp_path,
                        compass=load_array(live.ROOT / "config" / "array_example.json", 16000))
    live.from_file(tmp_path / "x.wav", det, 1.0, lambda t, r: got.append(r["bearing"]))
    assert [q is not None for q in got] == [False, True, True, False]
    assert abs(gap(got[1][0], 90)) <= 3                                     # 270 anticlockwise = 90 clockwise: right
    assert (tmp_path / "scores_direction.csv").read_text().splitlines()[0].endswith("bearing,agreement")
