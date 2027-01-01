"""Pretend to be the microphone box: plays a 4-channel recording through a fake USB port.

    uv run python scripts/fake_box.py recording.wav        # prints the port, e.g. /dev/pts/5
    uv run python -m ml_project.box --usb /dev/pts/5

Channels must be in the box's order, A1 A2 B1 B2, or give --channels. Repeats
the recording until stopped. Not for Windows, which has no such ports.
"""
import argparse
import os
import pty
import time
import tty

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ml_project.array_usb import RATE, pack

FRAMES = 256


def play(fd, x, speed=1.0, repeat=True, lose=0.0):
    rng, number, t0 = np.random.default_rng(0), 0, time.monotonic()
    while True:
        for i in range(0, len(x) - FRAMES + 1, FRAMES):
            if rng.random() >= lose:
                b = pack(number, x[i:i + FRAMES])
                while b:
                    b = b[os.write(fd, b):]
            number += 1
            time.sleep(max(0, t0 + number * FRAMES / RATE / speed - time.monotonic()))
        if not repeat:
            return


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav")
    ap.add_argument("--channels", type=int, nargs=4, default=[0, 1, 2, 3])
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--lose", type=float, default=0.0, help="share of blocks to lose")
    a = ap.parse_args()
    x, sr = sf.read(a.wav, dtype="float32", always_2d=True)
    x = x[:, a.channels]
    x = resample_poly(x, RATE, sr) if sr != RATE else x
    box, computer = pty.openpty()
    tty.setraw(computer)
    print(os.ttyname(computer), flush=True)
    play(box, (np.clip(x, -1, 1) * 32767).astype(np.int16), a.speed, lose=a.lose)


if __name__ == "__main__":
    main()
