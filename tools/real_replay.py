"""Run an isolated fresh export and verify all reviewed pixels, sampling the process tree."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import psutil

from nightburst.experiment import write_json
from nightburst.pipeline import METHODS, source_hash
from nightburst.real import ROOT, REAL, fingerprint, frozen_config
from tools.real_cases import sha, read


def main():
    base = (ROOT / "results").resolve(strict=True)
    if base.parent != ROOT or not (REAL / "manifest.json").is_file():
        raise ValueError("Complete the primary real-data run first")
    if not read(REAL / "manifest.json").get("reviews"):
        raise ValueError("This verification targets the original reviewed export")
    with TemporaryDirectory(prefix="replay-", dir=base) as directory:
        folder = Path(directory).resolve(strict=True)
        if folder.parent != base or not folder.name.startswith("replay-"):
            raise ValueError("Unexpected replay folder")
        start = time.perf_counter()
        with subprocess.Popen([sys.executable, "-B", "-m", "tools.real_cases", "--out", str(folder),
                               "--jobs", "2", "--reviewed"], cwd=ROOT) as child:
            root = psutil.Process(child.pid)
            samples, high = 0, 0
            while child.poll() is None:
                try:
                    workers = [root, *root.children(recursive=True)]
                except psutil.NoSuchProcess:
                    break
                rss = 0
                for process in workers:
                    try:
                        rss += process.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                high = max(rss, high)
                samples += 1
                time.sleep(.05)
            if child.wait():
                raise RuntimeError("Isolated export failed")
        elapsed = time.perf_counter() - start
        checked, shuffles = 0, 0
        for spec in frozen_config()["scenes"]:
            sid = spec["id"]
            before, after = REAL / sid, folder / sid
            for method in METHODS:
                name = method + ".png"
                if sha(before / name) != sha(after / name):
                    raise ValueError(f"PNG mismatch in {sid} · {method}")
                checked += 1
            key = "reveal_after_scoring.json"
            shuffles += int(read(before / key) != read(after / key))
        if sha(REAL / "original_ai_review.csv") != sha(folder / "original_ai_review.csv"):
            raise ValueError("Original labels did not survive a fresh shuffle")
        subprocess.run([sys.executable, "-B", "-m", "tools.verify_real", "--folder", str(folder)],
                       cwd=ROOT, check=True)
    result = dict(source_sha256=source_hash(), config_sha256=fingerprint(), identical_png=checked,
                  changed_shuffles=shuffles, jobs=2, export_tree_peak_rss_mib=high/2**20,
                  target_interval_ms=50, samples=samples, export_elapsed_s=elapsed)
    write_json(REAL / "replay_check.json", result)
    print(result)


if __name__ == "__main__":
    main()
