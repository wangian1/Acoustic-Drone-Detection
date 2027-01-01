import json
import os
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest

from ml_project import array_usb, box, live
from ml_project.array_usb import Parser, blocks, pack
from ml_project.direction import Finder, gap, load_array

from test_direction import arriving

BOX = live.ROOT / "config" / "array_box.json"
MICS, PAIRS = (json.loads(BOX.read_text())[k] for k in ("mics", "pairs"))
SOUND = np.random.default_rng(0).integers(-3000, 3000, (256 * 8, 4)).astype(np.int16)
PIECES = [pack(i, SOUND[256 * i:256 * (i + 1)]) for i in range(8)]


def feed(data, step=700):
    p, out = Parser(), []
    for i in range(0, len(data), step):
        out += p.feed(data[i:i + step])
    return p, np.concatenate(out)


def test_sound_survives_the_trip():
    p, x = feed(b"boot text DRN4 more" + b"".join(PIECES))
    assert np.array_equal(np.round(x * 32768), SOUND) and p.lost == 0


def test_lost_and_damaged_blocks_become_silence():
    bad = bytearray(PIECES[5])
    bad[100] ^= 1
    p, x = feed(b"".join(PIECES[:2] + PIECES[3:5] + [bytes(bad)] + PIECES[6:]))
    want = SOUND.copy()
    want[512:768] = want[5 * 256:6 * 256] = 0
    assert p.lost == 2 and np.array_equal(np.round(x * 32768), want)


def test_restart_of_the_board_is_noticed_and_numbers_wrap():
    p = Parser()
    assert len(p.feed(pack(0xFFFFFFFF, SOUND[:256]) + pack(0, SOUND[:256]))) == 2 and not p.restarted
    p.feed(pack(5000, SOUND[:256]) + pack(0, SOUND[:256]))
    assert p.restarted and p.lost == 0


@pytest.mark.skipif(not shutil.which("g++"), reason="needs a C++ compiler")
def test_the_boards_own_code_makes_the_same_blocks(tmp_path):
    rng = np.random.default_rng(1)
    raw = rng.integers(-2**31, 2**31, (2, 256, 2)).astype(np.int32)
    raw[:, :200] >>= 8                                     # mostly quiet enough, the rest too loud
    (tmp_path / "t.cpp").write_text(f'''#include <cstdio>
#include "{live.ROOT}/esp32/drone_mics/packet.h"
int main() {{ static int32_t a[512], b[512]; static Packet p;
  if (fread(a, 4, 512, stdin) != 512 || fread(b, 4, 512, stdin) != 512) return 1;
  fill(p, 77, a, b, 2); fwrite(&p, 1, sizeof p, stdout); }}''')
    subprocess.run(["g++", "-Wall", "-Werror", "-o", tmp_path / "t", tmp_path / "t.cpp"], check=True)
    got = subprocess.run([tmp_path / "t"], input=raw.tobytes(), capture_output=True, check=True).stdout
    v = np.concatenate([raw[0], raw[1]], 1) >> 12          # A1 A2 B1 B2
    assert got == pack(77, np.clip(v, -32768, 32767), clipped=int((np.abs(v + .5) > 32768).sum()), status=2)


@pytest.mark.parametrize("azimuth", range(0, 360, 45))
def test_two_pairs_find_every_direction(azimuth):
    x = arriving(azimuth, 15, MICS)
    x[:, 2:] = np.roll(x[:, 2:], 5, axis=0)                # one pair starts later than the other: must not matter
    a, _, p = Finder(MICS, 16000, pairs=PAIRS)(x)
    assert abs(gap(a, azimuth)) <= 4 and p > 0.5


def test_refuses_useless_pairs():
    for bad in ([[0, 1]], [[0, 1], [1, 0]], [[0, 0], [2, 3]], [[0, 1], [2, 9]]):
        with pytest.raises(ValueError):
            Finder(MICS, 16000, pairs=bad)


def station(tmp_path, score):
    det = live.Detector(dict(threshold_logit=0.0, rules=[dict(seconds=2, threshold=0.0)]), score=score, compass=load_array(BOX, 16000))
    return box.Station(det, ["A1", "A2", "B1", "B2"], box.Settings(tmp_path / "s.json"))


def test_station_shows_alert_and_direction(tmp_path):
    z = iter([9, 9, 9, -99, -99])
    s = station(tmp_path, lambda x: next(z))
    s.sound(arriving(270, 10, MICS, seconds=3)[:, :])      # 90 degrees to the right
    q = s.snapshot()
    assert q["alert"] and abs(gap(q["direction"]["bearing"], 90)) <= 4 and q["alerts"][0]["bearing"] is not None
    s.sound(arriving(270, 10, MICS, seconds=2))
    q = s.snapshot()
    assert not q["alert"] and q["alerts"][0]["lasted"] >= 0 and len(q["mics"]) == 4
    s.lost_box()
    q = s.snapshot()
    assert not q["connected"] and "direction" not in q


def test_unplugging_ends_the_alert(tmp_path):
    s = station(tmp_path, lambda x: 9)
    s.sound(arriving(0, 0, MICS, seconds=3))
    assert s.snapshot()["alert"] and s.alerts[0]["end"] is None
    s.lost_box()
    assert s.alerts[0]["end"] is not None


def test_test_mode_shows_direction_without_alert(tmp_path):
    s = station(tmp_path, lambda x: -99)
    s.sound(arriving(0, 0, MICS, seconds=3))
    assert "direction" not in s.snapshot()
    s.test_until = float("inf")
    s.sound(arriving(0, 0, MICS, seconds=1))
    assert abs(gap(s.snapshot()["direction"]["bearing"], 0)) <= 4 and not s.snapshot()["alert"]


def test_page_and_settings(tmp_path):
    s = station(tmp_path, lambda x: -99)
    server = box.serve(s, 0)
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def ask(path, body=None):
        q = urllib.request.Request(base + path, None if body is None else body.encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(q, timeout=5) as r:
            return r.read().decode()
    assert "Drone finder" in ask("/") and json.loads(ask("/state"))["connected"] is False
    assert json.loads(ask("/heading", '{"heading": 370}'))["heading"] == 10
    assert box.Settings(tmp_path / "s.json").heading == 10
    for bad in ('{"heading": "x"}', '{"heading": NaN}', '{"heading": true}', "[]", "{", "{}"):
        with pytest.raises(urllib.error.HTTPError) as e:
            ask("/heading", bad)
        assert e.value.code == 400
    assert json.loads(ask("/heading", '{"heading": null}'))["heading"] is None
    assert json.loads(ask("/test", '{"on": true}'))["test"] is True
    server.shutdown()


def test_finds_the_board_among_other_ports(monkeypatch):
    ports = [SimpleNamespace(device="COM3", vid=None), SimpleNamespace(device="COM4", vid=0x1A86), SimpleNamespace(device="COM5", vid=0x303A)]
    monkeypatch.setattr(array_usb.list_ports, "comports", lambda: ports)
    assert array_usb.find_port() == "COM5"
    ports.pop()
    assert array_usb.find_port() is None


def test_reads_from_a_port_and_notices_unplugging():
    pty, tty = pytest.importorskip("pty"), pytest.importorskip("tty")      # not on Windows
    port, computer = pty.openpty()
    tty.setraw(computer)
    path = os.ttyname(computer)
    s = blocks(path)
    t = threading.Timer(0.3, lambda: os.write(port, b"".join(PIECES[:2])))
    t.start()
    got = [next(s)[0], next(s)[0]]
    assert np.array_equal(np.round(np.concatenate(got) * 32768), SOUND[:512])
    os.close(computer)
    os.close(port)
    assert next(s)[0] is None
