"""Run with `uv run check_setup.py` to confirm the environment works on this machine."""
import platform

import librosa
import numpy as np
import torch

print(f"Python   {platform.python_version()} on {platform.system()}")
print(f"numpy    {np.__version__}")
print(f"librosa  {librosa.__version__}")
print(f"torch    {torch.__version__}")

if torch.cuda.is_available():
    device = "cuda"
    print(f"GPU      CUDA: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = "mps"
    print("GPU      Apple MPS")
else:
    device = "cpu"
    print("GPU      none (CPU only)")

x = torch.randn(1000, 1000, device=device)
print(f"Test matmul on {device}: OK ({(x @ x).shape})")

tone = librosa.tone(440, sr=22050, duration=1.0)
print(f"librosa test: OK (mel shape {librosa.feature.melspectrogram(y=tone, sr=22050).shape})")
