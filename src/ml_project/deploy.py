"""Numpy-only front end, ONNX export and INT8 quantization.

The exported network takes the normalized 64x101 image, so the device needs
only numpy, scipy and onnxruntime: no PyTorch and no librosa.
"""
import json
import time
from pathlib import Path

import numpy as np

from .features import HOP, N_FFT, N_MELS, SR


def highpass(x, hz):
    """Remove wind and handling rumble below `hz`. x: (..., samples), one second each."""
    from scipy.signal import butter, sosfiltfilt
    x = np.asarray(x, np.float32)
    return sosfiltfilt(butter(4, hz, "high", fs=SR, output="sos"), x, axis=-1, padlen=1600).astype(np.float32)


def mel_filters():
    import librosa
    return librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS).astype(np.float32)


class FrontEnd:
    """Same numbers as the training front end, in plain numpy."""

    def __init__(self, mu, sd, filters):
        self.mu, self.sd, self.fb = mu, sd, np.asarray(filters, np.float32)
        n = np.arange(N_FFT)
        self.win = (0.5 - 0.5 * np.cos(2 * np.pi * n / N_FFT)).astype(np.float32)

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        x = x - x.mean()
        x = x * (0.05 / max(float(np.sqrt((x ** 2).mean())), 1e-5))
        p = np.pad(x, N_FFT // 2)
        frames = np.lib.stride_tricks.sliding_window_view(p, N_FFT)[::HOP]
        P = np.abs(np.fft.rfft(frames * self.win, axis=1)).astype(np.float32) ** 2
        db = 10 * np.log10(np.maximum(self.fb @ P.T, 1e-10))
        db = np.maximum(db, db.max() - 80)
        return ((db - self.mu) / self.sd).astype(np.float32)[None, None]


class YamnetFrontEnd:
    """YAMNet's features (natural-log mel, 98 frames x 64 bands) in plain numpy."""

    def __init__(self, filters, cut=0):
        self.fb, self.cut = np.asarray(filters, np.float32), cut      # cut: high-pass in Hz, 0 for none
        self.win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32)

    def __call__(self, x):
        x = np.asarray(x, np.float32)
        x = x - x.mean()
        if self.cut:
            x = highpass(x, self.cut)
        x = x * (0.05 / max(float(np.sqrt((x ** 2).mean())), 1e-5))
        frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::HOP]
        m = np.abs(np.fft.rfft(frames * self.win, 512, axis=1)).astype(np.float32)
        return np.log(m @ self.fb.T + 0.001).astype(np.float32)[None, None]


def load_front(folder):
    z = np.load(Path(folder) / "frontend.npz")
    if "kind" in z and str(z["kind"]) == "yamnet":
        return YamnetFrontEnd(z["filters"], int(z["cut"]) if "cut" in z else 0)
    return FrontEnd(float(z["mu"]), float(z["sd"]), z["filters"])


def export(model, folder, calib_clips, cut=0):
    """Write model.onnx, model_int8.onnx and frontend.npz to `folder`.

    With `cut`, the device removes sound below that many Hz itself; pass
    unfiltered `calib_clips`. Only for YAMNet models.
    """
    import torch
    from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    if model.kind == "yamnet":
        np.savez(folder / "frontend.npz", kind="yamnet", filters=model.fb.numpy(), cut=cut)
    else:
        np.savez(folder / "frontend.npz", mu=model.mu.item(), sd=model.sd.item(), filters=mel_filters())
    front = load_front(folder)
    shape = front(np.zeros(len(calib_clips[0]))).shape       # the clip length is fixed at export
    f32, i8 = folder / "model.onnx", folder / "model_int8.onnx"
    torch.onnx.export(model.net, torch.zeros(shape), str(f32), input_names=["mel"],
                      output_names=["logit"], opset_version=17, dynamo=False,
                      dynamic_axes={"mel": {0: "n"}, "logit": {0: "n"}})

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"mel": front(c / 32768)} for c in calib_clips])

        def get_next(self):
            return next(self.it, None)

    prep = folder / "prep.onnx"
    quant_pre_process(str(f32), str(prep))
    quantize_static(str(prep), str(i8), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
    prep.unlink()
    return f32, i8


class OnnxDetector:
    """Score one-second clips with an exported model."""

    def __init__(self, folder, name="model_int8.onnx", threads=1):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        self.front = load_front(folder)
        self.sess = ort.InferenceSession(str(Path(folder) / name), o, providers=["CPUExecutionProvider"])

    def logit(self, x):
        return float(self.sess.run(None, {"mel": self.front(x)})[0].item())

    def timing(self, n=300):
        """Median milliseconds for (features, network), one CPU thread."""
        x = np.random.default_rng(0).normal(size=SR).astype(np.float32)
        a, b = [], []
        for _ in range(n):
            t0 = time.perf_counter()
            m = self.front(x)
            t1 = time.perf_counter()
            self.sess.run(None, {"mel": m})
            a.append(t1 - t0)
            b.append(time.perf_counter() - t1)
        return float(np.median(a) * 1e3), float(np.median(b) * 1e3)


class Ensemble:
    """Mean logit of several exported models."""

    def __init__(self, folders, name="model_int8.onnx"):
        self.members = [OnnxDetector(f, name) for f in folders]

    def logit(self, x):
        return float(np.mean([m.logit(x) for m in self.members]))


def load_detector(cfg, root):
    """The model, or the average of models, that a config file names."""
    return Ensemble([Path(root) / d for d in cfg.get("model_dirs") or [cfg["model_dir"]]], cfg["model"])


def load_config(path):
    return json.loads(Path(path).read_text())
