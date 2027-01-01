"""Starts the detector and opens the compass. The first time, it installs the three packages needed.

start.bat (Windows) and start.command (Mac) run this. Options are passed on, for example: --calibrate 45
"""
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".venv-laptop"                    # its own folder, so nothing else on the computer changes
NEEDS = ["numpy", "onnxruntime", "pyserial"]


def main():
    if sys.version_info < (3, 11):
        sys.exit(f"This needs Python 3.11 or newer; this is {sys.version.split()[0]}. Get it from https://www.python.org/downloads/")
    python = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    done = ENV / "installed.txt"
    if not python.exists() or not done.exists() or done.read_text().split() != NEEDS:
        print("First start: installing (needs internet, about a minute) ...", flush=True)
        venv.create(ENV, with_pip=True, clear=True)
        if subprocess.run([python, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--only-binary", ":all:", *NEEDS]).returncode:
            sys.exit("Installing did not work. Check the internet connection. If this Python is very new, install Python 3.13 instead.")
        done.write_text(" ".join(NEEDS))
    p = subprocess.Popen([python, "-m", "ml_project.box", *sys.argv[1:]], cwd=ROOT, env=os.environ | {"PYTHONPATH": str(ROOT / "src")})
    while True:
        try:
            sys.exit(p.wait())
        except KeyboardInterrupt:              # Ctrl+C reaches the detector too; wait for it to finish
            pass


if __name__ == "__main__":
    main()
