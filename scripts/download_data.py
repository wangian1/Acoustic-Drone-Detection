"""Download every public dataset the project uses into data/raw/.

    uv run python scripts/download_data.py                 # everything
    uv run python scripts/download_data.py polish_uav      # only the named Zenodo sets

Files already present with the right size are skipped, and Zenodo/figshare
files are checked against their published MD5. Read the licences in
DEVELOPMENT_LOG.md first: several sources are non-commercial or education-only.

DREGON is deliberately not fetched here: its site disallows automated agents.
Download its zips by hand into data/raw/dregon/ if you want them.
"""
import hashlib
import json
import re
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
GIT = {
    "DroneAudioDataset": ("https://github.com/saraalemadi/DroneAudioDataset",
                          "ec6139b3e17b9fe4b19eb54a7d6f4cf0c8e4b3c9"),
    "ESC-50": ("https://github.com/karolpiczak/ESC-50",
               "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"),
}
ZENODO = {"zenodo_fault": 7779574, "tut2017": 1040168, "idmt_traffic": 7551553,
          "polish_uav": 15190811, "dji_flip": 23613504,
          "fsd50k": 4060432, "tau_mobile": 3819968}
# Only the parts of the two big noise sets that are used.
PARTS = {"fsd50k": r"FSD50K\.(dev_audio.*|ground_truth\.zip|metadata\.zip)",
         "tau_mobile": r".*(audio\.(3|4|8|12|14|16)|meta)\.zip"}
FIGSHARE = {"salford": 22133411}


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def fetch(url, path, size, checksum):
    if path.exists() and path.stat().st_size == size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", part, url], check=True)
    if md5(part) != checksum:
        part.unlink()
        raise RuntimeError(f"checksum mismatch: {path.name}")
    part.rename(path)
    print("ok", path.relative_to(RAW), f"{size / 1e6:.0f} MB", flush=True)


def main(only=()):
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, commit) in ({} if only else GIT).items():
        d = RAW / name
        if not d.exists():
            subprocess.run(["git", "init", "-q", d], check=True)
            subprocess.run(["git", "-C", d, "fetch", "-q", "--depth", "1", url, commit], check=True)
            subprocess.run(["git", "-C", d, "checkout", "-q", "FETCH_HEAD"], check=True)
    for name, rec in ({} if only else FIGSHARE).items():
        for f in get_json(f"https://api.figshare.com/v2/articles/{rec}")["files"]:
            fetch(f["download_url"], RAW / name / f["name"], f["size"], f["computed_md5"])
    jobs = [(f["links"]["self"], RAW / name / f["key"], f["size"], f["checksum"].removeprefix("md5:"))
            for name, rec in ZENODO.items() if not only or name in only
            for f in get_json(f"https://zenodo.org/api/records/{rec}")["files"]
            if re.fullmatch(PARTS.get(name, ".*"), f["key"])]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda j: fetch(*j), jobs))
    print("all downloads complete")


if __name__ == "__main__":
    main(sys.argv[1:])
