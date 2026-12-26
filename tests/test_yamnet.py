import csv

import numpy as np
import pytest
import torch

from ml_project import data
from ml_project.deploy import OnnxDetector, export
from ml_project.models import YamnetDetector


def test_exported_yamnet_matches_torch(tmp_path):
    m = YamnetDetector(pretrained=False).eval()
    x = (np.random.default_rng(0).normal(size=(3, data.SR)) * 3000).astype(np.int16)
    want = m(torch.from_numpy(x).float() / 32768).detach().numpy()
    export(m, tmp_path, x)
    d = OnnxDetector(tmp_path, "model.onnx")
    np.testing.assert_allclose([d.logit(c / 32768) for c in x], want, atol=1e-3)


@pytest.mark.skipif(not YamnetDetector.WEIGHTS.exists(), reason="weights not downloaded")
def test_converted_weights_recognise_sounds():
    """With its original 521-class head the converted network must name everyday sounds."""
    w = torch.load(YamnetDetector.WEIGHTS)
    m = YamnetDetector().eval()
    names = [r[2] for r in list(csv.reader(open(m.WEIGHTS.with_name("yamnet_class_map.csv"))))[1:]]
    want = {"dog": "Dog", "chainsaw": "Chainsaw", "siren": "Siren", "rooster": "Chicken, rooster", "crying_baby": "Baby cry, infant cry"}
    ok = n = 0
    for path, *_, cat in data.iter_esc():
        if cat in want and n < 100:
            x = torch.from_numpy(np.stack([c for _, c in data.windows(data.load_audio(path)) if c.std() > 0.01] or [np.zeros(data.SR)])).float()
            with torch.no_grad():
                p = torch.sigmoid(m.net[:3](m.image(x)) @ w["head_w"].T + w["head_b"]).amax(0)
            ok, n = ok + (want[cat] in [names[i] for i in p.topk(5).indices]), n + 1
    assert ok / n > 0.75, ok / n


def test_highpass_removes_rumble_and_keeps_the_drone():
    from ml_project.deploy import YamnetFrontEnd, highpass
    t = np.arange(16000) / 16000
    drone, rumble = 0.01 * np.sin(2 * np.pi * 200 * t), 0.3 * np.sin(2 * np.pi * 15 * t + 1)
    mid = slice(2000, 14000)
    assert np.abs(highpass(rumble, 60)[mid]).max() < 0.01 * 0.3
    assert np.abs(highpass(drone + rumble, 60) - drone)[mid].max() < 0.1 * 0.01
    # The device filters by itself: rumble barely changes the features.
    fb = np.random.default_rng(0).random((64, 257)).astype(np.float32)
    f = YamnetFrontEnd(fb, 60)
    noise = np.random.default_rng(1).normal(size=16000) * 0.01
    assert np.abs(f(noise + rumble) - f(noise)).mean() < 0.05
