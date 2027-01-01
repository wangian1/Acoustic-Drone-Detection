"""Audio feature extraction.

Everything works on mono float audio at 16 kHz. The log-mel settings here are
the single source of truth: training and the live detector both call `log_mel`.
"""
import numpy as np

SR = 16000
N_FFT = 1024
HOP = 160
N_MELS = 64
N_MFCC = 20

MFCC_NAMES = [f"mfcc{i}_{s}" for s in ("mean", "std") for i in range(N_MFCC)]
FULL_NAMES = MFCC_NAMES + ["centroid", "spread", "flatness", "blade_pass_hz"]


def log_mel(x, sr=SR):
    """Return the 64-band log-mel spectrogram in dB, shape (64, frames).

    For 1 s of audio the shape is (64, 101). The dB reference is fixed at 1.0,
    so loudness is preserved and clips are comparable with each other.
    """
    import librosa
    S = librosa.feature.melspectrogram(
        y=np.asarray(x, dtype=np.float32), sr=sr,
        n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    return librosa.power_to_db(S, ref=1.0).astype(np.float32)


def blade_pass_hz(x, sr=SR, fmin=40.0, fmax=1000.0, n_harmonics=4):
    """Estimate the blade-pass frequency with a harmonic product spectrum.

    The spectrum is multiplied by copies of itself squeezed 2x, 3x, 4x; only
    the fundamental lines up in every copy. Logs are summed instead of
    multiplying, which avoids underflow. The search is limited to a plausible
    propeller range so DC and rumble cannot win. Silence returns 0.
    """
    x = np.asarray(x, dtype=np.float64)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    if X.max() < 1e-9:
        return 0.0
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    n = (len(X) - 1) // n_harmonics + 1
    log_x = np.log(X + 1e-12)
    hps = sum(log_x[::h][:n] for h in range(1, n_harmonics + 1))
    ok = (freqs[:n] >= fmin) & (freqs[:n] <= fmax)
    return float(freqs[:n][ok][np.argmax(hps[ok])])


def spectral_shape(x, sr=SR):
    """Centroid (Hz), spread (Hz) and flatness (0 tonal .. 1 noise-like)."""
    import librosa
    P = (np.abs(librosa.stft(np.asarray(x, dtype=np.float32),
                             n_fft=N_FFT, hop_length=HOP)) ** 2).mean(axis=1)
    P = P.astype(np.float64) + 1e-12
    f = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    p = P / P.sum()
    centroid = (f * p).sum()
    spread = np.sqrt(((f - centroid) ** 2 * p).sum())
    flatness = np.exp(np.log(P).mean()) / P.mean()
    return np.array([centroid, spread, flatness])


def mfcc_features(x, sr=SR):
    """40 numbers per clip: mean and std over time of 20 MFCCs."""
    import librosa
    m = librosa.feature.mfcc(S=log_mel(x, sr), n_mfcc=N_MFCC)
    return np.concatenate([m.mean(axis=1), m.std(axis=1)])


def full_features(x, sr=SR):
    """The 44-number baseline: MFCC summary, spectral shape and blade-pass."""
    return np.concatenate(
        [mfcc_features(x, sr), spectral_shape(x, sr), [blade_pass_hz(x, sr)]])
