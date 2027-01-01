"""Puts what the laptop needs in one file, drone-finder.zip (about 10 MB).

    python3 laptop/pack.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = [f"src/ml_project/{n}" for n in ("__init__.py", "array_usb.py", "box.py", "box_page.html", "deploy.py", "direction.py", "features.py", "live.py", "metrics.py")]
FILES += ["config/detector.json", "config/array_box.json", "laptop/start.py", "laptop/start.bat", "laptop/start.command", "laptop/README.md"]
FILES += [f"models/drone_2s_s{i}/{n}" for i in range(3) for n in ("model_int8.onnx", "frontend.npz")]
FILES += [f"esp32/drone_mics/{n}" for n in ("drone_mics.ino", "microphones.h", "packet.h")]

with zipfile.ZipFile(ROOT / "drone-finder.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(ROOT / f, "drone-finder/" + f)
print(f"{ROOT / 'drone-finder.zip'}: {(ROOT / 'drone-finder.zip').stat().st_size / 1e6:.1f} MB")
