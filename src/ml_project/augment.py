"""GPU waveform augmentation, following the recipe of Reuter et al. (2026).

Applied on the fly to 1-second training clips only. Each augmentation can be
switched off by name so its effect can be measured (ablation).
"""
import math

import torch
import torchaudio.functional as AF

SR = 16000
ALL = ("pitch", "noise", "mic", "mask")


def _pick(n, p, device):
    return torch.nonzero(torch.rand(n, device=device) < p).squeeze(1)


def half_clip(x, p=0.3):
    """Replace some clips, of either class, by half a second and its mirror.

    One drone source only has 0.5 s clips and is stored that way. Doing the
    same to random clips of both classes makes mirroring useless as a clue.
    """
    x, h = x.clone(), x.shape[1] // 2
    i = _pick(len(x), p, x.device)
    x[i, h:] = x[i, :h].flip(1)
    return x


def pitch_shift(x, semitones):
    """Shift pitch by resampling, keeping the length (tempo changes slightly).

    A drone is close to stationary over one second, so resampling is a faithful
    stand-in for a different motor speed.
    """
    n = x.shape[-1]
    ratio = 2 ** (semitones / 12)
    pos = torch.arange(n, device=x.device) * ratio
    pos = pos % (2 * (n - 1))                              # mirror at the end
    pos = torch.where(pos > n - 1, 2 * (n - 1) - pos, pos)
    i = pos.floor().long().clamp(max=n - 2)
    f = pos - i
    return x[..., i] * (1 - f) + x[..., i + 1] * f


def waveform_augment(x, y, noise_bank, which=ALL, snr_db=(10, 20), p_noise=0.33):
    """x: (batch, samples) float, y: labels, noise_bank: training negatives."""
    x, dev = x.clone(), x.device
    if "pitch" in which:                                   # drones only, 25 %
        for i in _pick(len(x), 0.25, dev).tolist():
            if y[i] > 0.5:
                s = float(torch.randint(1, 6, ())) * (1 if torch.rand(()) < 0.5 else -1)
                x[i] = pitch_shift(x[i], s)
    if "noise" in which:                                   # 10-20 dB SNR, 33 %
        i = _pick(len(x), p_noise, dev)
        if len(i):
            n = noise_bank[torch.randint(len(noise_bank), (len(i),), device=dev)].float() / 32768
            snr = snr_db[0] + (snr_db[1] - snr_db[0]) * torch.rand(len(i), 1, device=dev)
            ps = x[i].pow(2).mean(1, keepdim=True)
            pn = n.pow(2).mean(1, keepdim=True).clamp_min(1e-10)
            x[i] = x[i] + n * torch.sqrt(ps / pn / 10 ** (snr / 10))
    if "mic" in which:                                     # random EQ chain, 33 %
        i = _pick(len(x), 0.33, dev)
        if len(i):
            z = x[i]
            for _ in range(3):
                f0 = math.exp(float(torch.empty(()).uniform_(math.log(100), math.log(7000))))
                gain = float(torch.empty(()).uniform_(-8, 8))
                z = AF.equalizer_biquad(z, SR, f0, gain, Q=0.7)
            x[i] = z
    return x


def freq_mask(m, which=ALL, p=0.5, max_bands=12):
    """Blank a random block of mel bands. m: (batch, 1, mels, frames), normalized."""
    if "mask" in which:
        m = m.clone()
        for i in _pick(len(m), p, m.device).tolist():
            w = int(torch.randint(1, max_bands + 1, ()))
            a = int(torch.randint(0, m.shape[2] - w, ()))
            m[i, :, a:a + w] = 0
    return m


def far_away(x, noise_bank, p=0.4, metres=(20, 300), snr_db=(-10, 10)):
    """Make some clips, of either class, sound far away. Returns a new tensor.

    Air absorbs high frequencies (rough fit to ISO 9613 at 20 C), the ground
    adds a delayed echo, and outdoor noise is mixed in at up to 10 dB louder
    than the clip. Both classes get it, so that dullness is no clue.
    """
    x, dev = x.clone(), x.device
    i = _pick(len(x), p, dev)
    if not len(i):
        return x
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(len(i), 1, device=dev)  # noqa: E731
    d = torch.exp(u(math.log(metres[0]), math.log(metres[1])))
    n = noise_bank[torch.randint(len(noise_bank), (len(i),), device=dev)].float() / 32768
    x[i] = distant(x[i], d, u(5, 50), u(0.3, 0.9), n, u(*snr_db))
    return x


def distant(x, d, height, echo, noise, snr, mic=1.5):
    """x, noise: (batch, samples); the rest (batch, 1). Distances in metres."""
    n = x.shape[1]
    f = torch.fft.rfftfreq(2 * n, 1 / SR, device=x.device)[None]
    k = f / 1000
    air = 10 ** (-(0.003 * k + 0.0012 * k ** 2) * d / 20)
    delay = (torch.hypot(d, height + mic) - torch.hypot(d, height - mic)) / 343
    ground = 1 + echo * torch.exp(-2j * math.pi * f * delay)
    z = torch.fft.irfft(torch.fft.rfft(x, 2 * n) * air * ground, 2 * n)[:, :n]
    ps, pn = z.pow(2).mean(1, keepdim=True), noise.pow(2).mean(1, keepdim=True).clamp_min(1e-10)
    z = z + noise * torch.sqrt(ps / pn / 10 ** (snr / 10))
    return z * (0.9 / z.abs().amax(1, keepdim=True).clamp_min(0.9))      # no clipping
