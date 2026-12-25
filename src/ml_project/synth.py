"""Synthetic drone sessions from the primer (Lesson 5), for tests and demos."""
import numpy as np

SR = 16000


def harmonic(f0, t, n=6, decay=0.6):
    return sum((decay ** k) * np.sin(2 * np.pi * f0 * (k + 1) * t) for k in range(n))


def make_session(rng, has_drone):
    """Settings shared by every clip in one recording: mic, place, drone."""
    return {
        "has_drone": has_drone,
        "hum_f": rng.uniform(50, 400),
        "hum_amp": rng.uniform(0.1, 0.6),
        "noise": rng.uniform(0.3, 1.0),
        "tilt": rng.uniform(0.0, 0.9),
        "drone_f": rng.uniform(120, 300),
        "drone_amp": rng.uniform(0.08, 0.3),
    }


def make_clip(rng, s):
    t = np.arange(SR) / SR
    x = s["noise"] * rng.standard_normal(SR)
    x = np.convolve(x, [1 - s["tilt"], s["tilt"]], mode="same")
    x += s["hum_amp"] * harmonic(s["hum_f"], t, n=3, decay=0.5)
    if s["has_drone"]:
        x += s["drone_amp"] * harmonic(s["drone_f"] * rng.uniform(0.97, 1.03), t)
    return x.astype(np.float32)


def make_dataset(n_sessions=40, clips_per_session=25, seed=0):
    """Returns clips (n, 16000), labels (n,), session ids (n,)."""
    rng = np.random.default_rng(seed)
    X, y, groups = [], [], []
    for sid in range(n_sessions):
        s = make_session(rng, has_drone=(sid % 2 == 0))
        for _ in range(clips_per_session):
            X.append(make_clip(rng, s))
            y.append(int(s["has_drone"]))
            groups.append(sid)
    return np.stack(X), np.array(y), np.array(groups)
