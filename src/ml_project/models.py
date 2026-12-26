"""Networks and the shared training loop."""
import numpy as np
import torch
import torch.nn as nn
import torchaudio

from .augment import freq_mask, half_clip, waveform_augment
from .data import ROOT
from .features import HOP, N_FFT, N_MELS, SR

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def level(x, rms=0.05):
    """Bring every clip to the same loudness.

    Drone recordings are much louder than the backgrounds, and gain depends on
    the microphone, so absolute level is a shortcut the model must not see.
    """
    x = x - x.mean(-1, keepdim=True)
    return x * rms / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-5)


class LogMel(nn.Module):
    """Torch version of features.log_mel (checked against it in the tests)."""

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0,
            pad_mode="constant", norm="slaney", mel_scale="slaney")

    def forward(self, x):
        db = 10 * torch.log10(self.mel(x).clamp_min(1e-10))
        return torch.maximum(db, db.amax(dim=(-2, -1), keepdim=True) - 80).unsqueeze(1)


def small_cnn(width=24):
    """Four conv layers, about 80k parameters: small enough for a Raspberry Pi."""
    def block(a, b, pool=True):
        return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                *([nn.MaxPool2d(2)] if pool else [])]
    w = width
    return nn.Sequential(*block(1, w), *block(w, 2 * w), *block(2 * w, 2 * w),
                         *block(2 * w, 4 * w, pool=False),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                         nn.Linear(4 * w, 1))


class CNNDetector(nn.Module):
    """Waveform in, logit out. Normalization is fitted on training audio only."""
    kind = "cnn"

    def __init__(self, width=24):
        super().__init__()
        self.front, self.net = LogMel(), small_cnn(width)
        self.register_buffer("mu", torch.zeros(()))
        self.register_buffer("sd", torch.ones(()))

    def image(self, x):
        return (self.front(level(x)) - self.mu) / self.sd

    @torch.no_grad()
    def fit_norm(self, clips):
        m = torch.cat([self.front(level(c.to(self.mu.device).float() / 32768)) for c in clips.split(512)])
        self.mu.fill_(m.mean())
        self.sd.fill_(m.std())

    def forward(self, x, which=()):
        return self.net(freq_mask(self.image(x), which)).squeeze(1)


class ASTDetector(nn.Module):
    """AudioSet-pretrained Audio Spectrogram Transformer with a 1-logit head.

    AST expects ~10 s (1024 frames); its position embeddings are cut down to
    the first 128 frames so a 1 s clip costs a tenth of the compute.
    """
    NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"
    FRAMES = 128

    def __init__(self):
        super().__init__()
        from transformers import ASTForAudioClassification
        m = ASTForAudioClassification.from_pretrained(self.NAME)
        c = m.config
        nf = (c.num_mel_bins - c.patch_size) // c.frequency_stride + 1
        nt_old = (c.max_length - c.patch_size) // c.time_stride + 1
        nt = (self.FRAMES - c.patch_size) // c.time_stride + 1
        emb = m.audio_spectrogram_transformer.embeddings
        pos = emb.position_embeddings.data
        grid = pos[:, 2:].reshape(1, nf, nt_old, -1)[:, :, :nt].reshape(1, nf * nt, -1)
        emb.position_embeddings = nn.Parameter(torch.cat([pos[:, :2], grid], 1))
        self.body = m.audio_spectrogram_transformer
        self.head = nn.Linear(c.hidden_size, 1)
        self.kaldi = torchaudio.compliance.kaldi

    def fit_norm(self, clips):
        """AST keeps the AudioSet normalization it was pretrained with."""

    def image(self, x):
        out = []
        for w in level(x):   # same settings as ASTFeatureExtractor
            b = self.kaldi.fbank(w[None], sample_frequency=SR, window_type="hanning",
                                 num_mel_bins=128, htk_compat=True, use_energy=False,
                                 dither=0.0, frame_shift=10)
            out.append(nn.functional.pad(b, (0, 0, 0, self.FRAMES - len(b))))
        return (torch.stack(out) + 4.2677393) / (4.5689974 * 2)

    def forward(self, x, which=()):
        m = self.image(x)
        if "mask" in which:
            m = freq_mask(m.transpose(1, 2).unsqueeze(1), which, max_bands=24)
            m = m.squeeze(1).transpose(1, 2)
        return self.head(self.body(m).pooler_output).squeeze(1)


def yamnet_filters(n_fft=512, n_mels=64, lo=125.0, hi=7500.0):
    """TensorFlow's mel matrix: HTK scale, triangles drawn on the mel axis."""
    mel = lambda f: 1127.0 * np.log1p(np.asarray(f) / 700.0)  # noqa: E731
    f = mel(np.linspace(0, SR / 2, n_fft // 2 + 1))[None]
    e = np.linspace(mel(lo), mel(hi), n_mels + 2)[:, None]
    w = np.maximum(0, np.minimum((f - e[:-2]) / (e[1:-1] - e[:-2]), (e[2:] - f) / (e[2:] - e[1:-1])))
    w[:, 0] = 0
    return w.astype(np.float32)


class SameConv(nn.Module):
    """Conv + batch norm + ReLU with TensorFlow's asymmetric "same" padding."""

    def __init__(self, a, b, k, stride, groups=1):
        super().__init__()
        self.k, self.s = k, stride
        self.conv = nn.Conv2d(a, b, k, stride, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(b, eps=1e-4)

    def forward(self, x):
        pad = []
        for n in (int(x.shape[-1]), int(x.shape[-2])):
            p = max((-(-n // self.s) - 1) * self.s + self.k - n, 0)
            pad += [p // 2, p - p // 2]
        return torch.relu(self.bn(self.conv(nn.functional.pad(x, pad) if any(pad) else x)))


class YamnetDetector(nn.Module):
    """YAMNet (MobileNet v1, 3.2M weights, pretrained on AudioSet) with a 1-logit head."""
    kind = "yamnet"
    WEIGHTS = ROOT / "data" / "pretrained" / "yamnet.pt"
    # (stride, output channels) of the 13 depthwise-separable blocks
    BLOCKS = [(1, 64), (2, 128), (1, 128), (2, 256), (1, 256), (2, 512), *[(1, 512)] * 5, (2, 1024), (1, 1024)]

    def __init__(self, pretrained=True):
        super().__init__()
        layers, a = [SameConv(1, 32, 3, 2)], 32
        for s, b in self.BLOCKS:
            layers += [SameConv(a, a, 3, s, groups=a), SameConv(a, b, 1, 1)]
            a = b
        body = nn.Sequential(*layers)
        if pretrained:
            body.load_state_dict(torch.load(self.WEIGHTS)["net"])
        self.net = nn.Sequential(body, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(a, 1))
        self.register_buffer("fb", torch.from_numpy(yamnet_filters()))
        self.register_buffer("win", torch.hann_window(400, periodic=True))

    def fit_norm(self, clips):
        """Keeps the scaling it was pretrained with."""

    def image(self, x):
        m = torch.fft.rfft(level(x).unfold(-1, 400, HOP) * self.win, n=512).abs()
        return torch.log(m @ self.fb.T + 0.001).unsqueeze(1)          # (batch, 1, 98 frames, 64 bands)

    def forward(self, x, which=()):
        m = self.image(x)
        if "mask" in which:
            c = m.mean()            # masked bands get an average level, not a loud one
            m = freq_mask((m - c).transpose(2, 3), which).transpose(2, 3) + c
        return self.net(m).squeeze(1)


def _f(clips):
    return clips.to(DEVICE).float() / 32768


@torch.no_grad()
def predict(model, clips, batch=256):
    """Raw logits for int16 clips (numpy or tensor)."""
    model.eval()
    clips = torch.as_tensor(np.asarray(clips))
    with torch.autocast(DEVICE, torch.bfloat16, enabled=isinstance(model, ASTDetector)):
        return torch.cat([model(_f(c)).float().cpu() for c in clips.split(batch)]).numpy()


def train(model, clips, y, which=(), epochs=12, lr=1e-3, batch=64, seed=0,
          weights=None, teacher=None, alpha=0.7, temp=2.0, log=None, aug=None, far=None, hard=None):
    """Class-weighted training; pass a `teacher` model to distil.

    The teacher scores the same augmented audio the student hears, except that
    `far` (a function that makes clips sound distant) is applied for the student
    only: the teacher is worse at distance, so it judges the near version.
    Clips marked in `hard` (one bool each) learn from their label alone.

    There is no early stopping and no peeking at test data: the schedule is
    fixed in advance, so the test folds stay untouched.
    """
    torch.manual_seed(seed)
    model.to(DEVICE)
    X = torch.as_tensor(np.asarray(clips)).to(DEVICE)
    Y = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=DEVICE)
    model.fit_norm(X)
    if teacher is not None:
        teacher.to(DEVICE).eval()
    W = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    W = torch.as_tensor(W, dtype=torch.float32, device=DEVICE)
    # Both classes get half the total weight.
    for c in (0, 1):
        W[Y == c] *= 0.5 * len(Y) / W[Y == c].sum()
    H = torch.zeros(len(Y), dtype=torch.bool, device=DEVICE) if hard is None else torch.as_tensor(np.array(hard, bool), device=DEVICE)
    noise = X[Y == 0]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    steps = epochs * (len(X) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    bce = nn.functional.binary_cross_entropy_with_logits
    amp = isinstance(model, ASTDetector)
    for ep in range(epochs):
        model.train()
        order, total = torch.randperm(len(X), device=DEVICE), 0.0
        for k in range(len(X) // batch):
            i = order[k * batch:(k + 1) * batch]
            x = waveform_augment(half_clip(X[i].float() / 32768), Y[i], noise, which, **(aug or {}))
            heard = x if far is None else far(x)
            with torch.autocast(DEVICE, torch.bfloat16, enabled=amp):
                z = model(heard, which)
            z = z.float()
            loss = bce(z, Y[i], reduction="none")
            if teacher is not None:
                with torch.no_grad(), torch.autocast(DEVICE, torch.bfloat16):
                    target = teacher(x).float()
                soft = bce(z / temp, torch.sigmoid(target / temp), reduction="none") * temp ** 2
                loss = torch.where(H[i], loss, (1 - alpha) * loss + alpha * soft)
            loss = (loss * W[i]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        if log:
            log(f"  epoch {ep + 1}/{epochs} loss {total / (len(X) // batch):.4f}")
    return model
