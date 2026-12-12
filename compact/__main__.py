"""Run the E8.1 study and verify its saved comparisons."""
import argparse

import cv2
from . import audit, benchmark, match, phone, report, review, speed, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    actions.add_parser("report",help="Rebuild the offline page")
    actions.add_parser("train",help="Retrain without replacing the frozen weights")
    run = actions.add_parser("run",help="Repeat synthetic and real measurements, timings and analysis")
    run.add_argument("--jobs",type=int,choices=(1,2),default=2)
    verify = actions.add_parser("verify",help="Audit raw evidence and replay the measurements")
    verify.add_argument("--retrain",action="store_true",help="Repeat training of all three loss variants")
    serve = actions.add_parser("serve",help="Run the loopback-only pixel inspector")
    serve.add_argument("--port",type=int,default=8770)
    serve.add_argument("--open",action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.action=="train":
        print(train.replay())
        return
    if args.action=="serve":
        return report.serve(args.port,args.open)
    if args.action=="report":
        print(report.build())
        return
    if args.action=="run":
        train.record()
        if not (phone.PREVIOUS/"summary.json").is_file():
            parser.error("Existing HDR+ archives and fifth-stage phone results required")
        benchmark.run(jobs=args.jobs)
        phone.run()
        speed.run()
        match.run()
        review.run()
        print(report.build())
    else:
        if args.retrain:
            review.replay_variants()
            print("Reproduced all three training records",flush=True)
        match.run(verify=True)
        review.run(verify=True)
    print("Numerical replay",audit.verify(),flush=True)
    mobile = phone.verify()
    print("Phone",mobile["frames"],"frames",mobile["trace_rows"],"contributions",flush=True)
    print("Report and timings",report.verify(),flush=True)


if __name__=="__main__":
    main()
