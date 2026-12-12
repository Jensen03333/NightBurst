"""Run, rebuild, inspect or independently verify the R1 experiments."""
from __future__ import annotations

import argparse
import time

import cv2

from . import report

OUT = report.OUTPUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="action",required=True)
    run = cmds.add_parser("run",help="Run all phase-three numerical experiments and rebuild reports")
    run.add_argument("--jobs",type=int,choices=[1,2],default=2)
    cmds.add_parser("report",help="Build both offline pages from existing experiment records")
    cmds.add_parser("verify",help="Independently recompute diagnostics on the saved records")
    serve = cmds.add_parser("serve",help="Read-only local report viewer")
    serve.add_argument("--port",type=int,default=8767)
    serve.add_argument("--open",action="store_true")
    args = parser.parse_args()
    if args.action == "serve":
        return report.serve(args.port,args.open)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.action == "report":
        print(report.build())
        return
    from . import attribution, benchmark, causal, gallery, real, verify_benchmark
    start = time.perf_counter()
    if args.action == "run":
        if not (OUT.parent/"real/manifest.json").is_file():
            parser.error("The frozen second-stage export results/real is required")
        benchmark.run(jobs=args.jobs)
        causal.run(OUT/"causal")
        attribution.run(OUT/"attribution")
        real.run(OUT/"real")
        gallery.run()
        print(report.build())
    print("Benchmark",verify_benchmark.verify(OUT/"benchmark"),flush=True)
    print("Reference noise",causal.verify(OUT/"causal"),flush=True)
    print("Geometry controls",attribution.verify(OUT/"attribution"),flush=True)
    print("First-draw PNGs",gallery.run(verify=True),flush=True)
    tests = real.verify(OUT/"real")
    print("Real traces",tests["trace_rows"],"maximum reconstruction error",tests["max_reconstruction_error"])
    print("Verified reports",report.verify(),"in",round(time.perf_counter()-start,1),"s")


if __name__=="__main__":
    main()
