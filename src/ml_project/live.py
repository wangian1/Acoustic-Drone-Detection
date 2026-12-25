"""Live detector: ring buffer -> score -> smoothing over seconds -> alert + log.

With "average_seconds": m in the config, it alerts when the mean of the last m
scores reaches the threshold; otherwise when k of the last n scores do.

    uv run python -m ml_project.live --mic                 # listen to a microphone
    uv run python -m ml_project.live --file flight.wav     # replay a recording
    uv run python -m ml_project.live --calibrate --mic --seconds 600
"""
import argparse
import collections
import csv
import datetime as dt
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .deploy import load_config, load_detector
from .metrics import calibrate_threshold

SR = 16000
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "detector.json"
# Seconds with less sound than this (-80 dBFS) are not scored: below it, 16-bit
# rounding distorts plain background into false alerts. They count as ordinary
# background (its median score), so one quiet second does not block an alert.
# Both numbers are measured in scripts/quiet_check.py.
QUIET, QUIET_LOGIT = 1e-4, -6.2


class Detector:
    def __init__(self, cfg, score=None, log_dir=None):
        self.cfg = cfg
        self.score = score or load_detector(cfg, ROOT).logit
        self.threshold, self.average = cfg["threshold_logit"], cfg.get("average_seconds")
        self.k = cfg.get("k")
        self.recent = collections.deque(maxlen=self.average or cfg["n"])
        self.buf, self.pos, self.filled = np.zeros(SR, np.float32), 0, 0
        self.lock = threading.Lock()       # audio arrives on another thread
        self.log = None
        if log_dir:
            self.dir = Path(log_dir)
            (self.dir / "clips").mkdir(parents=True, exist_ok=True)
            new = not (self.dir / "scores.csv").exists()
            self.file = open(self.dir / "scores.csv", "a", newline="")
            self.log = csv.writer(self.file)
            if new:
                self.log.writerow(["time", "score", "level_dbfs", "fired", "alert", "latency_ms", "clip"])

    def push(self, x):
        """Overwrite the oldest samples in the one-second ring buffer."""
        x = np.asarray(x, np.float32)[-SR:]
        with self.lock:
            i = (self.pos + np.arange(len(x))) % SR
            self.buf[i] = x
            self.pos = (self.pos + len(x)) % SR
            self.filled = min(SR, self.filled + len(x))

    def last_second(self):
        with self.lock:
            return np.roll(self.buf, -self.pos)

    def check(self, now=None):
        """Score the last second. Returns None until a full second is buffered."""
        if self.filled < SR:
            return None
        t0, x = time.perf_counter(), self.last_second()
        quiet = x.std() <= QUIET
        z = QUIET_LOGIT if quiet else self.score(x)
        fired = not quiet and z >= self.threshold
        self.recent.append(z if self.average else fired)
        mean = float(np.mean(self.recent)) if self.average and len(self.recent) == self.average else None
        alert = mean is not None and mean >= self.threshold if self.average else sum(self.recent) >= self.k
        ms = (time.perf_counter() - t0) * 1e3
        r = {"score": float(1 / (1 + np.exp(-z))), "logit": z, "mean": mean, "fired": fired, "alert": alert, "ms": ms}
        if self.log:
            now, clip = now or dt.datetime.now(), ""
            if alert and (fired or self.average):
                import soundfile as sf
                clip = now.strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".wav"
                sf.write(self.dir / "clips" / clip, x, SR)
            level = 20 * np.log10(x.std() + 1e-9)
            self.log.writerow([now.isoformat(timespec="milliseconds"), f"{r['score']:.4f}",
                               f"{level:.1f}", int(fired), int(alert), f"{ms:.2f}", clip])
            self.file.flush()
        return r


def show(t, r):
    bar = "#" * int(r["score"] * 30)
    print(f"{t:7.1f}s  {r['score']:.2f} |{bar:<30}| {'hit ' if r['fired'] else '    '}"
          f"{'  *** DRONE ALERT ***' if r['alert'] else ''}", flush=True)


def from_file(path, det, hop, on_result):
    from .data import load_audio
    x, step = load_audio(path), int(hop * SR)
    for i in range(0, len(x) - step + 1, step):
        det.push(x[i:i + step])
        r = det.check()
        if r:
            on_result((i + step) / SR, r)


def from_mic(det, hop, seconds, device, on_result):
    try:
        import sounddevice as sd
    except OSError as e:
        sys.exit(f"Microphone support needs PortAudio ({e}).\nOn Ubuntu/Raspberry Pi: sudo apt install libportaudio2")
    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=SR // 10, device=device,
                        callback=lambda d, *_: det.push(d[:, 0].copy())):
        t0 = due = time.monotonic()
        while seconds is None or time.monotonic() - t0 < seconds:
            due += hop
            time.sleep(max(0, due - time.monotonic()))
            r = det.check()
            if r:
                on_result(time.monotonic() - t0, r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mic", action="store_true")
    src.add_argument("--file")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--device", help="input device name or number (see: python -m sounddevice)")
    ap.add_argument("--seconds", type=float, help="stop after this long")
    ap.add_argument("--log", default=ROOT / "data" / "live")
    ap.add_argument("--calibrate", action="store_true",
                    help="record drone-free background here and save a new threshold")
    a = ap.parse_args()
    cfg = load_config(a.config)
    det = Detector(cfg, log_dir=None if a.calibrate else a.log)
    device = int(a.device) if a.device and a.device.isdigit() else a.device
    logits = []

    def on_result(t, r):
        logits.append(r["mean"] if det.average else r["logit"])
        show(t, r)

    try:
        if a.file:
            from_file(a.file, det, cfg["hop_seconds"], on_result)
        else:
            from_mic(det, cfg["hop_seconds"], a.seconds, device, on_result)
    except KeyboardInterrupt:
        pass
    if a.calibrate:
        logits = [z for z in logits if z is not None]
        need = int(np.ceil(1 / cfg["target_fa"]))
        if len(logits) < need:
            sys.exit(f"only {len(logits)} scores; need at least {need} for a {cfg['target_fa']:.2%} false-alarm rate")
        # A quiet room must not make the detector jumpier than it was shipped.
        floor = cfg.setdefault("shipped_threshold_logit", cfg["threshold_logit"])
        cfg["threshold_logit"] = max(floor, calibrate_threshold(logits, cfg["target_fa"]))
        cfg["calibrated_on"] = f"{len(logits)} local background scores, {dt.date.today()}"
        Path(a.config).write_text(json.dumps(cfg, indent=2) + "\n")
        print(f"new threshold: logit {cfg['threshold_logit']:.3f}, saved to {a.config}")


if __name__ == "__main__":
    main()
