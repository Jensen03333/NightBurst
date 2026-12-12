"""Run and verify the stage-seven motion stability and phone study."""
import argparse

import cv2

from . import audit, benchmark, match, phone, repeat, report, review, speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    actions.add_parser("report",help="Rebuild the local page and evidence index")
    run = actions.add_parser("run",help="Repeat all measurements, including serial timings")
    run.add_argument("--jobs",type=int,choices=(1,2),default=2)
    actions.add_parser("verify",help="Replay measurements and check the existing timing records")
    serve = actions.add_parser("serve",help="Start the loopback-only pixel viewer")
    serve.add_argument("--port",type=int,default=8771)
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
        if not (phone.PREVIOUS/"summary.json").is_file() or not (
                benchmark.compact.DEFAULT/"lantern/evidence.npz").is_file():
            parser.error("Stage six phone and development archives required")
        benchmark.run(jobs=args.jobs)
        phone.run()
        speed.run()
        match.run()
        repeat.run()
        review.run()
        print(report.build(),flush=True)
    else:
        match.run(verify=True)
        supplement = repeat.run(verify=True)
        print("Extra draws",sum(s["pooled"]["count"] for s in supplement["scenes"]),flush=True)
        review.run(verify=True)
    print("Primary replay",audit.verify(),flush=True)
    mobile = phone.verify()
    print("Phone",mobile["frames"],"frames",mobile["trace_rows"],"rows",flush=True)
    print("Report and timings",report.verify(),flush=True)


if __name__=="__main__":
    main()
