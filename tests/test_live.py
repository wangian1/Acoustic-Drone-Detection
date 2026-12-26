import csv
import json

import numpy as np
import soundfile as sf
import torch

from ml_project import live
from ml_project.deploy import OnnxDetector, export
from ml_project.live import Detector
from ml_project.models import CNNDetector
from ml_project.synth import make_clip, make_session

CFG = dict(threshold_logit=0.0, k=3, n=5)


def test_ring_buffer_keeps_last_second():
    d = Detector(CFG, score=lambda x: 0)
    x = np.arange(40000, dtype=np.float32)
    for i in range(0, 40000, 700):
        d.push(x[i:i + 700])
    assert np.array_equal(d.latest(), x[-16000:])


def test_no_score_before_one_second():
    d = Detector(CFG, score=lambda x: 0)
    d.push(np.ones(8000))
    assert d.check() is None


def test_three_of_five_and_logging(tmp_path):
    z = iter([1, -1, 1, -1, 1, -1, -1, -1])
    d = Detector(CFG, score=lambda x: next(z), log_dir=tmp_path)
    d.push(np.random.default_rng(0).normal(size=16000))
    assert [d.check()["alert"] for _ in range(8)] == [False] * 4 + [True] + [False] * 3
    rows = list(csv.DictReader(open(tmp_path / "scores.csv")))
    assert len(rows) == 8 and len(list((tmp_path / "clips").glob("*.wav"))) == 1


def test_onnx_matches_torch(tmp_path):
    rng = np.random.default_rng(0)
    clips = np.stack([(0.1 * make_clip(rng, make_session(rng, i % 2 == 0)) * 32767).astype(np.int16)
                      for i in range(24)])
    m = CNNDetector(8)
    m.fit_norm(torch.tensor(clips).to(next(m.parameters()).device))
    m.eval()
    export(m, tmp_path, clips)
    with torch.no_grad():
        want = m(torch.tensor(clips / 32768, dtype=torch.float32)).numpy()
    got = [OnnxDetector(tmp_path, "model.onnx").logit(c / 32768) for c in clips[:]]
    assert np.abs(want - got).max() < 1e-2
    assert np.isfinite(OnnxDetector(tmp_path).logit(clips[0] / 32768))


def test_mean_of_last_seconds():
    z = iter([9, 0, 0, 0, 0, 1, 0, 0, 0, 9])
    d = Detector(dict(threshold_logit=1.0, average_seconds=5), score=lambda x: next(z))
    d.push(np.random.default_rng(0).normal(size=16000))
    # Silent until five scores exist, then the mean of exactly the last five.
    assert [d.check()["alert"] for _ in range(10)] == [False] * 4 + [True] + [False] * 4 + [True]


def test_calibration_never_lowers_the_shipped_threshold(tmp_path, monkeypatch):
    cfg = tmp_path / "c.json"
    for bias, want in ((-5.0, 1.0), (4.0, 4.0)):
        cfg.write_text(json.dumps(dict(threshold_logit=1.0, average_seconds=5, hop_seconds=1.0, target_fa=0.1)))
        monkeypatch.setattr(live, "load_detector", lambda *_, b=bias: type("D", (), {"logit": lambda self, x: b})())
        sf.write(tmp_path / "x.wav", np.random.default_rng(0).normal(size=30 * 16000) * 0.1, 16000)
        monkeypatch.setattr("sys.argv", ["live", "--file", str(tmp_path / "x.wav"), "--calibrate", "--config", str(cfg)])
        live.main()
        assert abs(json.loads(cfg.read_text())["threshold_logit"] - want) < 1e-6


def test_one_quiet_second_does_not_block_an_alert():
    d = Detector(dict(threshold_logit=2.0, average_seconds=5), score=lambda x: 9.0)
    loud, quiet = np.random.default_rng(0).normal(size=16000) * 0.1, np.zeros(16000)
    got = []
    for x in [loud] * 4 + [quiet] + [quiet] * 4:
        d.push(x)
        got.append(d.check()["alert"])
    # Mean with one quiet second: (4 * 9 - 6.2) / 5 = 5.96. Silence alone never alerts.
    assert got[:4] == [False] * 4 and got[4] and not got[-1]


def test_two_rules_fast_and_patient():
    cfg = dict(threshold_logit=5.0, clip_seconds=2, rules=[dict(seconds=2, threshold=5.0), dict(seconds=30, threshold=0.0)])
    noise = np.random.default_rng(0).normal(size=16000)

    def run(scores):
        z, out = iter(scores), []
        d = Detector(cfg, score=lambda x: next(z))
        d.push(noise)
        assert d.check() is None                  # two seconds must be buffered
        for _ in scores:
            d.push(noise)
            out.append(d.check()["alert"])
        return out
    assert run([-6] * 30 + [9, 9]) == [False] * 31 + [True]          # loud: two scores are enough
    slow = run([-6] * 30 + [4] * 30)                                  # faint: only the long mean reaches its threshold
    assert slow.index(True) == 47 and slow[-1]
