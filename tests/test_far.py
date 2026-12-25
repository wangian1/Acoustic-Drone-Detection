import torch

from ml_project.augment import SR, distant, far_away


def _c(v):
    return torch.tensor([[float(v)]])


def test_distance_dulls_and_noise_is_at_the_asked_level():
    torch.manual_seed(0)
    x, n = 0.05 * torch.randn(1, SR), 0.05 * torch.randn(1, SR)
    quiet = lambda d: distant(x, _c(d), _c(20), _c(0), n, _c(200))  # noqa: E731
    P = lambda z: torch.fft.rfft(z).abs()[0] ** 2  # noqa: E731
    ratio = lambda z: P(z)[6000:].sum() / P(z)[200:1000].sum()  # noqa: E731
    assert ratio(quiet(200)) < 0.1 * ratio(quiet(20))
    clean, mixed = quiet(100), distant(x, _c(100), _c(20), _c(0), n, _c(-10))
    snr = 10 * torch.log10(clean.pow(2).mean() / (mixed - clean).pow(2).mean())
    assert abs(float(snr) + 10) < 0.2


def test_far_away_keeps_input_and_shape():
    torch.manual_seed(0)
    x, bank = 0.1 * torch.randn(64, SR), torch.randint(-3000, 3000, (20, SR), dtype=torch.int16)
    before = x.clone()
    z = far_away(x, bank)
    assert torch.equal(x, before) and z.shape == x.shape and torch.isfinite(z).all()
    changed = (z != x).any(1).float().mean()
    assert 0.2 < changed < 0.6 and z.abs().max() <= 0.91
