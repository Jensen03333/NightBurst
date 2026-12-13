"""Run the nine historical validators in separate processes, without overwriting experiments."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/delivery"
STAGES = ("pilot", "real", "refine", "contour", "learn", "compact", "steady", "subpixel", "boundary")


def arguments(stage):
    if stage not in STAGES:
        raise ValueError("Unknown experiment")
    return {"pilot": ["tools.verify_results"], "real": ["tools.verify_real"]}.get(stage, [stage, "verify"])


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def stamp(stage, root=ROOT):
    report = root / "results" / stage / "report.html"
    return {"stage": stage, "module": arguments(stage), "report_sha256": digest(report)}


def phase_replay(root=ROOT):
    from tools import phase_sweep
    base = root / "results/phase_sweep"
    tmp = root / ".local/tmp"
    tmp.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=tmp, prefix="phase-check-") as path:
        out = Path(path)
        phase_sweep.run(out)
        files = ("measurements.csv", "profiles.csv", "report.html")
        for name in files:
            if digest(out/name) != digest(base/name):
                raise ValueError(f"Phase sweep differs in {name}")
        def summary(p):
            data = json.loads((p/"summary.json").read_text(encoding="utf8"))
            del data["peak_working_set_mib"]
            return data
        if summary(out) != summary(base):
            raise ValueError("Phase sweep settings or measurements changed")
    return {name: digest(base/name) for name in (*files, "summary.json")}


def audit(stage):
    # The commands read the original data and never issue a new training or timing run.
    reference = stamp(stage)
    args = [sys.executable, "-B", "-m", *arguments(stage)]
    print(f"Checking {stage}", flush=True)
    run = subprocess.run(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         env=dict(os.environ, PYTHONOPTIMIZE="0", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1",
                                  OMP_NUM_THREADS="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1"),
                         encoding="utf8", errors="replace")
    if run.returncode:
        raise RuntimeError(f"{stage} failed ({run.returncode})\n{run.stdout[-3000:]}")
    if stamp(stage) != reference:
        raise ValueError(f"{stage} report changed during verification")
    print(f"OK {stage}  {run.stdout.rstrip().splitlines()[-1][:160]}", flush=True)
    return reference


def validate(data, root=ROOT):
    if data.get("schema") != 1 or data.get("stages") != [stamp(s, root) for s in STAGES]:
        raise ValueError("Incomplete checks or a changed offline report")
    files = ("measurements.csv", "profiles.csv", "report.html", "summary.json")
    if data.get("phase_sweep") != {k: digest(root/"results/phase_sweep"/k) for k in files}:
        raise ValueError("Phase sweep record changed")
    if data.get("runner_sha256") != digest(root/"delivery/checks.py"):
        raise ValueError("Changed final validator")


def run(jobs):
    # Queue the longer experiments first and preserve the numerical order in the receipt.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {s: pool.submit(audit, s) for s in reversed(STAGES)}
        results, failures = {}, []
        for stage, future in pending.items():
            try:
                results[stage] = future.result()
            except Exception as exc:
                failures.append(f"{stage}  {exc}")
    if failures:
        raise RuntimeError("\n".join(failures))
    data = dict(schema=1, stages=[results[s] for s in STAGES], phase_sweep=phase_replay(),
                runner_sha256=digest(ROOT/"delivery/checks.py"))
    validate(data)
    OUT.mkdir(exist_ok=True, parents=True)
    tmp = OUT/"checks.json.tmp"
    tmp.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    tmp.replace(OUT/"checks.json")
    print("Verified all nine stages and the independent two-frame phase sweep.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    run(parser.parse_args().jobs)
