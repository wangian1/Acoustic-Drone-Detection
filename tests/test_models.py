import numpy as np
import torch

from ml_project.augment import pitch_shift, waveform_augment
from ml_project.data import SR, dad_groups, windows
from ml_project.features import blade_pass_hz, log_mel
from ml_project.models import CNNDetector, LogMel, predict, train
from ml_project.synth import harmonic, make_clip, make_session


def test_torch_log_mel_matches_librosa():
    rng = np.random.default_rng(0)
    for s in (make_session(rng, True), make_session(rng, False)):
        x = 0.1 * make_clip(rng, s)
        assert np.abs(LogMel()(torch.tensor(x)[None])[0, 0].numpy() - log_mel(x)).max() < 0.05


def test_pitch_shift_moves_blade_pass():
    t = np.arange(SR) / SR
    x = torch.tensor(harmonic(200, t), dtype=torch.float32)
    assert abs(blade_pass_hz(pitch_shift(x, 12).numpy()) - 400) < 4


def test_noise_snr():
    x = torch.randn(300, SR) * 0.1
    bank = (torch.randn(10, SR) * 3000).to(torch.int16)
    d = (waveform_augment(x, torch.ones(300), bank, ("noise",)) - x).pow(2).mean(1)
    snr = 10 * torch.log10(0.01 / d[d > 0])
    assert 9.8 < snr.min() and snr.max() < 20.2 and 0.2 < (d > 0).float().mean() < 0.46


def test_windows_never_zero_pad():
    x = np.ones(int(1.024 * SR), np.float32)
    assert len(list(windows(x))) == 1
    w = list(windows(np.ones(int(0.7 * SR), np.float32)))
    assert len(w) == 1 and w[0][1].shape == (SR,) and w[0][1].min() == 1
    assert not list(windows(np.ones(100, np.float32)))


def test_strict_groups_merge_slices():
    assert dad_groups("B_S2_D1_067-bebop_000_", True)[0] == dad_groups("mixed_3-bebop_001_", True)[0]
    assert dad_groups("4-160999-A-103", False)[0] == dad_groups("4-160999-A-100", False)[0] == "esc:160999"
    assert dad_groups("4-160999-A-103", False)[1] != dad_groups("4-160999-A-100", False)[1]


def test_cnn_learns_a_loud_drone():
    rng = np.random.default_rng(0)
    y = np.arange(400) % 2
    x = []
    for lab in y:
        s = make_session(rng, bool(lab))
        s["drone_amp"] = 1.0
        x.append(make_clip(rng, s) * 0.1)
    x = (np.clip(np.stack(x), -1, 1) * 32767).astype(np.int16)
    m = train(CNNDetector(8), x[:300], y[:300], which=("noise", "mic", "mask"), epochs=8, batch=32)
    z = predict(m, x[300:])
    assert ((z > 0) == y[300:]).mean() > 0.9


def test_mixed_files_carry_their_background():
    from ml_project.data import esc_group, noise_parents
    # The clip a listener flagged as "an animal": a crying baby was mixed in.
    assert "esc:151080" in noise_parents("mixed_membo_61-membo_001_")
    assert noise_parents("mixed_61-bebop_000_") == noise_parents("mixed_membo_61-membo_001_")
    assert esc_group(151085) == esc_group(151080)
    assert noise_parents("Membo_0_000-membo_000_") == ""


def test_hard_clips_ignore_the_teacher():
    class Wrong(torch.nn.Module):
        def __init__(self, z):
            super().__init__()
            self.z = z

        def forward(self, x):
            return torch.full((len(x),), self.z, device=x.device)

    x = np.random.default_rng(0).integers(-3000, 3000, (32, 16000)).astype(np.int16)
    y = np.arange(32) % 2

    def gap(hard):
        out = []
        for z in (9.0, -9.0):
            torch.manual_seed(0)
            out.append(train(CNNDetector(8), x, y, epochs=1, batch=16, teacher=Wrong(z), hard=hard).state_dict())
        return max(float((p.float() - q.float()).abs().max()) for p, q in zip(*(o.values() for o in out)))

    assert gap(np.ones(32, bool)) < 1e-3 < gap(None)
