"""Local E8 experiment, training replay, audit and offline report."""
import argparse

import cv2

from . import assess, audit, benchmark, endtoend, phone, rematch, report, speed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("train", help="Reproduce the frozen model in results/learn/training")
    sub.add_parser("report", help="Rebuild just the local report and inventory")
    run = sub.add_parser("run", help="Rerun all evaluations using the frozen weights")
    run.add_argument("--jobs", type=int, choices=(1,2), default=2)
    verify = sub.add_parser("verify", help="Read back evidence and replay the frozen model")
    verify.add_argument("--retrain", action="store_true", help="Additionally verify CPU training")
    serve = sub.add_parser("serve", help="Local read-only study with arbitrary pixel selection")
    serve.add_argument("--port", type=int, default=8769)
    serve.add_argument("--open", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    if args.action == "serve":
        return report.serve(args.port,args.open)
    if args.action == "report":
        print(report.build())
        return
    if args.action == "train":
        print(assess.replay_training(assess.OUT/"training"))
        return
    if args.action == "run":
        if not phone.PREVIOUS.joinpath("summary.json").is_file():
            parser.error("Existing HDR+ phone projections and fourth-stage replay are required")
        assess.training_record()
        speed.run()
        benchmark.run(jobs=args.jobs)
        assess.run()
        rematch.run()
        phone.run()
        endtoend.run()
        print(report.build(),flush=True)
    else:
        if args.retrain:
            print("CPU replay", assess.replay_training(assess.ROOT/".local/phase5/verify"))
        assess.run(verify=True)
        rematch.run(verify=True)
    print("Synthetic audit",audit.verify(),flush=True)
    timing = speed.verify()
    print("Timing", len(timing["scenes"]), "scenes", timing["rounds"], "rounds")
    mobile = phone.verify()
    print("Phone",mobile["frames"],"frames",mobile["trace_rows"],"rows",flush=True)
    print("DNG to E8 RGB, median ms",endtoend.verify()["median_ms"]["total"],flush=True)
    print("Report", report.verify(),flush=True)


if __name__ == "__main__":
    main()
