"""KumamoTech's audio is inside ROS bags; save microphone 1 as 16 kHz WAV.

    uv run --with rosbags python scripts/extract_kumamotech.py

Each message holds 16 channels of 512 float samples and advances by 160.
"""
import numpy as np
import soundfile as sf
from rosbags.rosbag1 import Reader

from ml_project.data import RAW

d = RAW / "dregon" / "SPCUP19_KumamoTech_data"
for bag in sorted(d.glob("*.bag")):
    with Reader(bag) as r:
        con = [c for c in r.connections if c.topic == "/HarkWave"]
        # The first channel's samples start 16*(4+2048) bytes from the end.
        x = np.concatenate([np.frombuffer(raw[-16 * 2052 + 4:][:640], "<f4")
                            for _, _, raw in r.messages(connections=con)])
    x = x / 32768 if np.abs(x).max() > 2 else x
    print(bag.name, f"{len(x) / 16000:.1f} s  peak {np.abs(x).max():.3f}  rms {x.std():.4f}")
    sf.write(bag.with_suffix(".wav"), x.astype(np.float32), 16000)
