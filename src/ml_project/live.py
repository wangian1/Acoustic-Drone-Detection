"""Live detector: ring buffer -> score -> smoothing over seconds -> alert + log.

With "average_seconds": m in the config, it alerts when the mean of the last m
scores reaches the threshold; otherwise when k of the last n scores do. With
"rules": [{"seconds": 2, "threshold": x}, ...] it alerts when any of several
means reaches its own threshold. "clip_seconds" is what the model hears at once.

    uv run python -m ml_project.live --mic                 # listen to a microphone
    uv run python -m ml_project.live --file flight.wav     # replay a recording
    uv run python -m ml_project.live --calibrate --mic --seconds 600
    uv run python -m ml_project.live --mic --array config/array_example.json    # several microphones: also direction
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
from .direction import load_array

SR = 16000
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "config" / "detector.json"
# Seconds with less sound than this (-80 dBFS) are not scored: below it, 16-bit
# rounding distorts plain background into false alerts. They count as ordinary
# background (its median score), so one quiet second does not block an alert.
# Both numbers are measured in scripts/quiet_check.py.
QUIET, QUIET_LOGIT = 1e-4, -6.2


class Detector:
    def __init__(self, cfg, score=None, log_dir=None, compass=None):
        self.cfg, self.compass = cfg, compass
        self.score = score or load_detector(cfg, ROOT).logit
        self.threshold, self.average = cfg["threshold_logit"], cfg.get("average_seconds")
        self.k = cfg.get("k")
        self.rules = [(q["seconds"], q["threshold"]) for q in cfg.get("rules", [])]
        if self.average:
            self.rules = [(self.average, self.threshold)]
        self.recent = collections.deque(maxlen=max(m for m, _ in self.rules) if self.rules else cfg["n"])
        self.size = SR * cfg.get("clip_seconds", 1)
        self.buf, self.pos, self.filled = np.zeros(self.size, np.float32), 0, 0
        self.lock = threading.Lock()       # audio arrives on another thread
        self.log = None
        if log_dir:
            self.dir = Path(log_dir)
            (self.dir / "clips").mkdir(parents=True, exist_ok=True)
            path = self.dir / ("scores_direction.csv" if compass else "scores.csv")
            new = not path.exists()
            self.file = open(path, "a", newline="")
            self.log = csv.writer(self.file)
            if new:
                self.log.writerow(["time", "score", "level_dbfs", "fired", "alert", "latency_ms", "clip"] + (["bearing", "agreement"] if compass else []))

    def push(self, x):
        """Overwrite the oldest samples in the ring buffer. With a compass, x is (samples, channels)."""
        if self.compass:
            self.compass.push(x)
            x = np.asarray(x)[:, self.compass.channels[0]]
        x = np.asarray(x, np.float32)[-self.size:]
        with self.lock:
            i = (self.pos + np.arange(len(x))) % self.size
            self.buf[i] = x
            self.pos = (self.pos + len(x)) % self.size
            self.filled = min(self.size, self.filled + len(x))

    def latest(self):
        with self.lock:
            return np.roll(self.buf, -self.pos)

    def means(self):
        """Mean of the last m scores for each rule; None until min(m, 5) scores exist."""
        z = list(self.recent)
        return [float(np.mean(z[-m:])) if len(z) >= min(m, 5) else None for m, _ in self.rules]

    def check(self, now=None):
        """Score the latest clip. Returns None until a full clip is buffered."""
        if self.filled < self.size:
            return None
        t0, x = time.perf_counter(), self.latest()
        quiet = x.std() <= QUIET
        z = QUIET_LOGIT if quiet else self.score(x)
        fired = not quiet and z >= self.threshold
        self.recent.append(z if self.rules else fired)
        means = self.means()
        alert = any(v is not None and v >= t for v, (_, t) in zip(means, self.rules)) if self.rules else sum(self.recent) >= self.k
        # Only during an alert: otherwise it would point at any passing car.
        where = self.compass.bearing() if self.compass and alert and not quiet else None
        ms = (time.perf_counter() - t0) * 1e3
        r = {"score": float(1 / (1 + np.exp(-z))), "logit": z, "means": means, "fired": fired, "alert": alert, "ms": ms, "bearing": where}
        if self.log:
            now, clip = now or dt.datetime.now(), ""
            if alert and (fired or self.rules):
                import soundfile as sf
                clip = now.strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".wav"
                sf.write(self.dir / "clips" / clip, x, SR)
            level = 20 * np.log10(x.std() + 1e-9)
            self.log.writerow([now.isoformat(timespec="milliseconds"), f"{r['score']:.4f}",
                               f"{level:.1f}", int(fired), int(alert), f"{ms:.2f}", clip]
                              + ([f"{where[0]:.0f}", f"{where[1]:.2f}"] if where else ["", ""] if self.compass else []))
            self.file.flush()
        return r


def show(t, r):
    bar = "#" * int(r["score"] * 30)
    print(f"{t:7.1f}s  {r['score']:.2f} |{bar:<30}| {'hit ' if r['fired'] else '    '}"
          f"{'  *** DRONE ALERT ***' if r['alert'] else ''}"
          f"{'  direction {:.0f} deg (agreement {:.2f})'.format(*r['bearing']) if r['bearing'] else ''}", flush=True)


def from_file(path, det, hop, on_result):
    from .data import load_audio
    step = int(hop * SR)
    if det.compass:
        import soundfile as sf
        from scipy.signal import resample_poly
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        need = max(det.compass.channels) + 1
        if x.shape[1] < need:
            sys.exit(f"{path} has {x.shape[1]} channel(s); the array file needs {need}")
        x = resample_poly(x, SR, sr).astype(np.float32) if sr != SR else x
    else:
        x = load_audio(path)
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
    with sd.InputStream(samplerate=SR, channels=max(det.compass.channels) + 1 if det.compass else 1, dtype="float32", blocksize=SR // 10, device=device,
                        callback=lambda d, *_: det.push(d.copy() if det.compass else d[:, 0].copy())):
        t0 = due = time.monotonic()
        while seconds is None or time.monotonic() - t0 < seconds:
            due += hop
            time.sleep(max(0, due - time.monotonic()))
            r = det.check()
            if r:
                on_result(time.monotonic() - t0, r)


def save_calibration(cfg, logits, path):
    """Thresholds from drone-free sound. logits: for each rule (or the single threshold) its scores."""
    from .metrics import calibrate_threshold
    # With several rules, target_fa is the share of time allowed for each of them.
    few, need = min(map(len, logits)), int(np.ceil(1 / cfg["target_fa"]))
    if few < need:
        sys.exit(f"only {few} scores; need at least {need} for a {cfg['target_fa']:.2%} false-alarm rate")
    # A quiet room must not make the detector jumpier than it was shipped.
    for z, (q, key) in zip(logits, [(r, "threshold") for r in cfg.get("rules", [])] or [(cfg, "threshold_logit")]):
        q[key] = max(q.setdefault("shipped_" + key, q[key]), calibrate_threshold(z, cfg["target_fa"]))
        print(f"new threshold: logit {q[key]:.3f}, saved to {path}")
    if cfg.get("rules"):
        cfg["threshold_logit"] = cfg["rules"][0]["threshold"]
    cfg["calibrated_on"] = f"{few} local background scores, {dt.date.today()}"
    Path(path).write_text(json.dumps(cfg, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--mic", action="store_true")
    src.add_argument("--file")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--device", help="input device name or number (see: python -m sounddevice)")
    ap.add_argument("--array", help="file with microphone positions: also show the direction (see ml_project/direction.py)")
    ap.add_argument("--seconds", type=float, help="stop after this long")
    ap.add_argument("--log", default=ROOT / "data" / "live")
    ap.add_argument("--calibrate", action="store_true",
                    help="record drone-free background here and save a new threshold")
    a = ap.parse_args()
    cfg = load_config(a.config)
    det = Detector(cfg, log_dir=None if a.calibrate else a.log, compass=load_array(a.array, SR) if a.array else None)
    device = int(a.device) if a.device and a.device.isdigit() else a.device
    logits = [[] for _ in det.rules or [0]]

    def on_result(t, r):
        for v, z in zip(logits, r["means"] if det.rules else [r["logit"]]):
            if z is not None:
                v.append(z)
        show(t, r)

    try:
        if a.file:
            from_file(a.file, det, cfg["hop_seconds"], on_result)
        else:
            from_mic(det, cfg["hop_seconds"], a.seconds, device, on_result)
    except KeyboardInterrupt:
        pass
    if a.calibrate:
        save_calibration(cfg, logits, a.config)


if __name__ == "__main__":
    main()
