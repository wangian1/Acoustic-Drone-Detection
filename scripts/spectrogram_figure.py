"""Draw results/spectrogram.png for the README: what the live model sees.

Exactly the model's own input (its front end, 2 seconds). The drone panels are
one Berne flight (CC BY 4.0), one near and one far; the third is
an ESC-50 clip (by soundbytez, freesound.org, CC BY). Hand-picked as clear examples, not typical results.
"""
import io
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import soundfile as sf  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import berne_test as b  # noqa: E402

from ml_project import data  # noqa: E402
from ml_project.deploy import load_config, load_detector, load_front  # noqa: E402
from ml_project.live import CONFIG  # noqa: E402

SR, FLIGHT = data.SR, "Phantom4-linear flight-02 12-47"
BIRD = data.RAW / "ESC-50" / "audio" / (sys.argv[1] if len(sys.argv) > 1 else "1-100038-A-14.wav")
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
INK, SOFT = "#191919", "#666666"
HZ = [250, 500, 1000, 2000, 4000, 7000]


def berne(piece, start):
    p = [q for q in b.pieces() if q[0] == FLIGHT][piece]
    with zipfile.ZipFile(b.ZIP) as z:
        x, sr = sf.read(io.BytesIO(z.read(p[2])), dtype="float32", always_2d=True)
        g = pd.read_csv(io.BytesIO(z.read(p[3])))
    x = resample_poly(x[:, 0], 1, sr // SR).astype(np.float32)[start * SR:(start + 2) * SR]
    g = g[(g.time >= start) & (g.time < start + 2)]
    return x, float(np.hypot(g.X, g.Y).mean())


def band(hz):
    """Position of a frequency among the 64 bands."""
    mel = lambda f: 1127 * np.log1p(np.asarray(f) / 700)  # noqa: E731
    e = np.linspace(mel(125), mel(7500), 66)
    return np.interp(mel(hz), e[1:-1], np.arange(64))


def main():
    det, front = load_detector(load_config(CONFIG), data.ROOT), load_front(data.ROOT / "models" / "drone_2s_s0")
    (near, dn), (far, df) = berne(7, 24), berne(21, 4)
    x, sr = sf.read(BIRD, dtype="float32")
    bird = resample_poly(x, 160, 441).astype(np.float32)[:2 * SR]
    panels = [(f"Drone at {dn:.0f} m", "Steady lines from the propellers", near),
              (f"Same drone at {df:.0f} m", "The lines sink into the background", far),
              ("Birdsong, no drone", "Short, moving marks", bird)]
    im = [front(p[2])[0, 0].T for p in panels]
    print([round(det.logit(p[2]), 1) for p in panels])
    lo, hi = np.percentile(im, 20), np.percentile(im, 99.7)
    fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.5), sharey=True, layout="constrained")
    for a, (title, sub, _), m in zip(ax, panels, im):
        h = a.imshow(m, origin="lower", aspect="auto", cmap=BLUES, vmin=lo, vmax=hi, extent=(0, 2, -.5, 63.5), interpolation="nearest")
        a.set_title(title + "\n", loc="left", fontsize=11.5, fontweight="bold", color=INK)
        a.text(0, 1.03, sub, transform=a.transAxes, color=SOFT, fontsize=9)
        a.set_xticks([0, 1, 2], ["0 s", "1 s", "2 s"])
        a.set_yticks(band(HZ), [f"{q / 1000:g} kHz" if q >= 1000 else f"{q} Hz" for q in HZ])
        a.tick_params(length=0, labelcolor=SOFT, labelsize=9)
        a.spines[:].set_visible(False)
    ax[0].set_ylabel("Pitch, low to high", color=SOFT, fontsize=9)
    c = fig.colorbar(h, ax=ax, shrink=.75, aspect=24, pad=.015)
    c.set_ticks([lo, hi], labels=["quiet", "loud"])
    c.ax.tick_params(length=0, labelcolor=SOFT, labelsize=9)
    c.outline.set_visible(False)
    fig.savefig(data.ROOT / "results" / "spectrogram.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
