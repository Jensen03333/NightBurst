"""Run with the project-local Python or the Windows launchers."""
import argparse
from pathlib import Path
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]


def serve(inspector, port, open_browser):
    from .web import make_server
    with make_server(inspector, port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"NightBurst · {url} · Ctrl+C to stop", flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(prog="nightburst")
    tasks = parser.add_subparsers(dest="command", required=True)
    web = tasks.add_parser("demo", help="Run the local synthetic pixel inspector")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--open", action="store_true", help="Open the default browser")
    export = tasks.add_parser("export", help="Generate the 640 x 384 demonstration evidence")
    export.add_argument("--seed", type=int, default=42)
    export.add_argument("--variant", choices=range(4), default=0, type=int)
    experiment = tasks.add_parser("evaluate", help="Run the locked synthetic evaluation")
    experiment.add_argument("--config", type=Path, default=ROOT / "configs/pilot.json")
    tasks.add_parser("report", help="Regenerate HTML from stored measurements")
    real = tasks.add_parser("dng", help="Process a local payload_N*.dng folder, no downloads")
    real.add_argument("directory", type=Path)
    real.add_argument("--inspect", action="store_true", help="Open an interactive window on the chosen crop")
    real.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    real.add_argument("--noise", nargs=2, type=float, metavar=("SLOPE", "INTERCEPT"))
    real.add_argument("--shading", choices=("auto", "off", "required"), default="auto")
    for sub in (real, export):
        sub.add_argument("--tau", type=float, default=1.0)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    if args.command == "demo":
        from .web import demo_inspector
        serve(demo_inspector(), args.port, args.open)
        return
    if args.command in ("evaluate", "report"):
        if args.command == "evaluate":
            from .experiment import experiment
            experiment(args.config, out / "pilot")
        from .report import build_report
        print(build_report(out / "pilot"))
        return
    from .export import export_burst
    scene = None
    if args.command == "export":
        from .synthetic import example
        start = time.perf_counter()
        c, scene = example(variant=args.variant, seed=args.seed)
        c.metadata["variant"] = args.variant
        suffix = "" if args.tau == 1.0 else f"_tau{args.tau:g}"
        target = out / f"sample_{args.variant}_{args.seed}{suffix}"
    else:
        from .dng import load_burst
        start = time.perf_counter()
        c = load_burst(args.directory, roi=args.roi, noise=args.noise, shading=args.shading)
        c.metadata["burst_folder"] = args.directory.resolve().name
        x, y, w, h = c.metadata["roi"]
        label = f"local_{args.directory.resolve().name}_{x}_{y}_{w}x{h}_tau{args.tau:g}"
        target = out / label
        version = 1
        while target.exists():
            version += 1
            target = out / f"{label}_{version}"
        for warning in c.metadata["warnings"]:
            print(f"Warning • {warning}")
    elapsed = time.perf_counter() - start
    times = export_burst(c, target, scene=scene, tau=args.tau, decode_s=elapsed)
    print(target)
    print(times)
    if args.command == "dng" and args.inspect:
        from .web import Inspector
        serve(Inspector(c, points={}, title="本地窗口"), 0, True)


if __name__ == "__main__":
    main()
