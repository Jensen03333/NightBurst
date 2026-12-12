"""Run, audit, rebuild and view the local fourth-stage study."""
from __future__ import annotations

import argparse

import cv2

from . import audit, benchmark, diagnose, phone, report, speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    run = sub.add_parser("run",help="Rerun numerical experiments and rebuild the dashboard")
    run.add_argument("--jobs",type=int,choices=(1,2),default=2)
    sub.add_parser("report",help="Rebuild the offline report")
    verify = sub.add_parser("verify",help="Recreate the numerical results and audit stored artifacts")
    verify.add_argument("--jobs",type=int,choices=(1,2),default=2)
    serve = sub.add_parser("serve",help="Launch read-only local pixel inspection")
    serve.add_argument("--port",type=int,default=8768)
    serve.add_argument("--open",action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.action=="serve":
        return report.serve(args.port,args.open)
    if args.action=="report":
        print(report.build())
        return
    if args.action=="run":
        for path in ("real/manifest.json","refine/real/summary.json","refine/benchmark/summary.json"):
            if not (report.OUT.parent/path).is_file():
                parser.error("The archived phone and R1 experiments are required")
        # Keep the stopwatch separate from all concurrent and image-export work.
        speed.run()
        diagnose.run()
        benchmark.run(jobs=args.jobs)
        phone.run()
        print(report.build())
    else:
        benchmark.run(jobs=args.jobs,verify=True)
    print("Paired audit",audit.verify(),flush=True)
    print("R1 component audit",diagnose.verify(),flush=True)
    cost = speed.verify()
    print("Timing audit",len(cost["scenes"]),"scenes",cost["rounds"],"rounds",flush=True)
    actual = phone.verify()
    print("Phone audit",actual["frames"],"frames",actual["trace_rows"],"contributions",flush=True)
    print("Dashboard",report.verify(),flush=True)


if __name__=="__main__":
    main()
