"""The laptop program: microphone box on USB in, compass on the screen out.

    uv run python -m ml_project.box               # opens http://127.0.0.1:8080 in the browser

It scores the sound once a second with the live detector (config/detector.json),
works out the direction from the two microphone pairs (config/array_box.json),
and shows the alert and a compass on a page that only this computer can open.
Only numpy, onnxruntime and pyserial are needed; laptop/start.py installs them.

Directions are measured from the arrow on the box. If the page knows which way
the arrow points, it shows real compass directions.
"""
import argparse
import collections
import http.server
import json
import math
import os
import queue
import sys
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np

from .array_usb import PAIR_NAMES, RATE, blocks
from .deploy import load_config
from .direction import load_array
from .live import CONFIG, ROOT, Detector, save_calibration

PAGE = Path(__file__).with_name("box_page.html")
TOO_LATE = 3                                   # seconds of waiting sound after which some is skipped


class Settings:
    """What the page can change, kept in a file."""

    def __init__(self, path):
        self.path, self.heading = Path(path), None
        try:
            self.heading = self.clean(json.loads(self.path.read_text()).get("heading"))
        except (OSError, ValueError, AttributeError, TypeError):
            pass

    @staticmethod
    def clean(v):
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError("heading must be a number or null")
        return float(v) % 360

    def set(self, v):
        self.heading = self.clean(v)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.path.with_suffix(".tmp")            # whole or not at all, if the power goes
        new.write_text(json.dumps({"heading": self.heading}))
        new.replace(self.path)


class Station:
    """Turns sound into the state that the page shows."""

    def __init__(self, det, names, settings):
        self.det, self.names, self.settings = det, names, settings
        self.lock, self.test_until = threading.Lock(), 0.0
        self.second, self.have = [], 0
        self.alerts, self.alert_since = collections.deque(maxlen=20), None
        self.late, self.last, self.direction = 0, None, None
        self.state = {"connected": False}
        self.scores = None                     # while calibrating: for each rule its means

    def restart(self):
        """Forget the past: what comes next does not follow on from it."""
        self.second, self.have = [], 0
        self.det.recent.clear()
        self.det.filled = 0
        self.det.compass.buf = self.det.compass.buf[:0]

    def lost_box(self):
        self.restart()
        with self.lock:
            if self.alert_since is not None:
                self.alerts[0]["end"] = time.time()
            self.alert_since, self.last, self.direction = None, None, None
            self.state = {"connected": False}

    def sound(self, x, parser=None, waiting=0):
        """Add sound (samples, 4); scores whenever a full second has come in."""
        while len(x):
            n = min(len(x), RATE - self.have)
            self.second.append(x[:n])
            self.have, x = self.have + n, x[n:]
            if self.have == RATE:
                s, self.second, self.have = np.concatenate(self.second), [], 0
                self.check(s, parser, waiting)

    def check(self, s, parser, waiting):
        self.det.push(s)
        if waiting > TOO_LATE:                 # too slow: catch up instead of falling ever further behind
            self.late += 1
            return
        r = self.det.check()
        if self.scores is not None and r:
            for q, v in zip(self.scores, r["means"]):
                if v is not None:
                    q.append(v)
        now, test = time.time(), time.monotonic() < self.test_until
        where = r and r["bearing"]
        if test and not where:
            where = self.det.compass.bearing()
        sure = None
        if r and self.det.rules:
            m = [v - t for v, (_, t) in zip(r["means"], self.det.rules) if v is not None]
            sure = 1 / (1 + math.exp(-max(m))) if m else None
        with self.lock:
            self.last = time.monotonic()
            if r and r["alert"]:
                if self.alert_since is None:
                    self.alert_since = now
                    self.alerts.appendleft({"start": now, "end": None, "bearing": None})
                if where:
                    self.alerts[0]["bearing"] = where[0]
            elif self.alert_since is not None:
                self.alert_since, self.alerts[0]["end"] = None, now
            if where:
                self.direction = (self.last, where)
            status = parser.status if parser else 0
            level = 20 * np.log10(np.maximum(s.std(0), 1e-5))
            self.state = {"connected": True, "alert": bool(r and r["alert"]), "match": sure, "ms": r and round(r["ms"]),
                          "mics": [{"name": n, "level": round(float(v), 1)} for n, v in zip(self.names, level)],
                          "failed": [n for i, n in enumerate(PAIR_NAMES) if status >> i & 1],
                          "lost": parser.lost if parser else 0, "clipped": parser.clipped if parser else 0, "late": self.late}

    def snapshot(self):
        with self.lock:
            t, out = time.monotonic(), dict(self.state)
            if self.last is not None:
                out["age"] = round(t - self.last, 1)
            if self.direction:
                at, (b, p) = self.direction
                out["direction"] = {"bearing": round(b), "agreement": round(p, 2), "age": round(t - at, 1)}
            now = time.time()                  # ages, not times: simpler for the page
            out |= {"heading": self.settings.heading, "test": t < self.test_until,
                    "since": self.alert_since and round(now - self.alert_since),
                    "alerts": [{"ago": round(now - a["start"]), "lasted": round((a["end"] or now) - a["start"]),
                                "bearing": a["bearing"] and round(a["bearing"])} for a in list(self.alerts)[:5]]}
        return out


def handler(station):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version, timeout = "HTTP/1.1", 20

        def reply(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/state":
                self.reply(200, station.snapshot())
            elif path in ("/", "/index.html"):
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self.reply(404, {"error": "not here"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 1000 or "json" not in self.headers.get("Content-Type", ""):
                    self.close_connection = True
                    return self.reply(400, {"error": "need a little JSON"})
                q = json.loads(self.rfile.read(n))
                if self.path == "/heading":
                    station.settings.set(q["heading"])
                elif self.path == "/test":
                    station.test_until = time.monotonic() + 300 if q["on"] is True else 0.0     # ends by itself
                else:
                    return self.reply(404, {"error": "not here"})
                self.reply(200, station.snapshot())
            except (ValueError, KeyError, TypeError) as e:
                self.reply(400, {"error": str(e)})
            except OSError as e:
                self.reply(500, {"error": f"could not save: {e}"})

        def log_message(self, *a):
            pass
    return Handler


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"      # on Windows this would let two programs share the port


def serve(station, port):
    s = Server(("127.0.0.1", port), handler(station))      # this computer only
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


def run(station, source, until=lambda: False):
    """Reads on a thread of its own, so a slow check does not lose sound."""
    waiting, parser = queue.Queue(), None

    def read():
        for x, p in source:
            again = x is not None and p.restarted
            if again:
                p.restarted = False
            waiting.put((x, p, again))
        waiting.put(None)
    threading.Thread(target=read, daemon=True).start()
    while not until():
        try:
            item = waiting.get(timeout=0.5)    # Windows notices Ctrl+C only between waits
        except queue.Empty:
            continue
        if item is None:
            break
        x, parser, again = item
        if x is None:
            station.lost_box()
            continue
        if again:
            station.restart()
        station.sound(x, parser, waiting.qsize() * len(x) / RATE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8080, help="of the page")
    ap.add_argument("--no-browser", action="store_true", help="do not open the page")
    ap.add_argument("--usb", help="USB port of the box, such as COM5, if not found by itself")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--array", default=ROOT / "config" / "array_box.json")
    ap.add_argument("--settings", default=ROOT / "data" / "box_settings.json")
    ap.add_argument("--log", help="folder for scores and the sound of alerts (needs soundfile; about 230 MB per hour of alert)")
    ap.add_argument("--calibrate", type=float, metavar="MINUTES",
                    help="listen to drone-free sound with the box for this long (at least 30), then save new thresholds")
    a = ap.parse_args()
    names = json.loads(Path(a.array).read_text()).get("names", ["1", "2", "3", "4"])
    det = Detector(load_config(a.config), log_dir=a.log, compass=load_array(a.array, RATE))
    station = Station(det, names, Settings(a.settings))
    try:
        if a.calibrate:
            station.scores, need = [[] for _ in det.rules], a.calibrate * 60
            print(f"listening for {a.calibrate:g} minutes; there must be no drone", flush=True)
            run(station, blocks(a.usb), until=lambda: len(station.scores[0]) >= need)
            return save_calibration(det.cfg, station.scores, a.config)
        url = f"http://127.0.0.1:{a.port}"
        try:
            serve(station, a.port)
        except OSError:
            sys.exit(f"Port {a.port} is taken. Is the program already running? Then open {url}, or add --port {a.port + 1}.")
        print(f"The compass is at {url}\nTo stop, press Ctrl+C or close this window.", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        run(station, blocks(a.usb))
    except KeyboardInterrupt:
        print("stopped" + (", nothing saved" if a.calibrate else ""))


if __name__ == "__main__":
    main()
