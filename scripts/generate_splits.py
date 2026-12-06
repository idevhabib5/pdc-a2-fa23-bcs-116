"""Download Food-101 meta files and run split.py for FA23-BCS-116."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
META_DIR = ROOT / ".cache" / "food-101" / "meta"
BASE = "https://raw.githubusercontent.com/alpapado/food-101/master/data/meta"


def download_meta() -> Path:
    META_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("classes.txt", "train.txt", "test.txt"):
        url = f"{BASE}/{name}"
        dest = META_DIR / name
        print("GET", url)
        dest.write_bytes(urlopen(url, timeout=120).read())
    return META_DIR.parent


def main() -> None:
    food_dir = download_meta()
    cfg = ROOT / "config" / "FA23-BCS-116.json"
    cmd = [sys.executable, str(ROOT / "split.py"), str(cfg), str(food_dir), str(ROOT)]
    print("Running", cmd)
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
