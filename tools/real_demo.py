"""Loopback-only NightBurst workbench for the frozen Google HDR+ burst list."""
from __future__ import annotations

import argparse
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import cv2

from nightburst.real import ROOT, frozen_config, load_scene
from nightburst.web import ASSETS, Inspector, make_server
from tools.real_diagnostics import PROBES

REPORTS = {
    "/real": "results/real/report.html",
    "/phase": "results/phase_sweep/report.html",
    "/report": "results/pilot/report.html",
}


class RealWorkbench:
    """Map each request to one frozen id. No shared current-scene preference.

    The selected id belongs to the page, so separate tabs cannot inadvertently
    inspect each other's frames. Only one inspector and its arrays are retained.
    """

    def __init__(self):
        cfg = frozen_config()
        self.scenes = {s["id"]: s for s in cfg["scenes"]}
        self.menu = [{"id": key, "title": spec.get("title") or key}
                     for key, spec in self.scenes.items()]
        self.default_id = self.menu[0]["id"]
        self.tau = cfg["tau"]
        self._inspector = None
        self._lock = Lock()

    def _get(self, key):
        if self._inspector is not None and self._inspector.meta["scene_id"] == key:
            return self._inspector
        # Drop the old DNG crop, flow and render cache before reading new frames.
        self._inspector = None
        spec = self.scenes[key]
        cap = load_scene(spec)
        _, h, w = cap.dn.shape
        points = dict(spec["points"], center=[w // 2, h // 2])
        inspector = Inspector(cap, points=points, title=spec.get("title") or key)
        if key in PROBES:
            points["posthoc"] = PROBES[key]["point"]
            inspector.meta["probe_name"] = PROBES[key]["name"]
        inspector.meta.update(scene_id=key, scenes=self.menu, tau=self.tau,
                              display_gain=spec["display_gain"],
                              category=spec.get("category", ""))
        self._inspector = inspector
        return inspector

    def request(self, path):
        url = urlsplit(path)
        params = parse_qs(url.query, keep_blank_values=True, max_num_fields=8)
        selection = params.get("scene", [self.default_id])
        if len(selection) != 1 or selection[0] not in self.scenes:
            raise ValueError("Unknown or ambiguous scene")
        if url.path in ASSETS:
            name, mime = ASSETS[url.path]
            return mime + "; charset=utf-8", (ROOT / "demo" / name).read_bytes()
        if url.path in REPORTS:
            return "text/html; charset=utf-8", (ROOT / REPORTS[url.path]).read_bytes()
        if url.path not in ("/api/meta", "/api/image", "/api/pixel"):
            raise FileNotFoundError
        # Keep the lock through computation and serialization. A second tab can
        # switch the cache only after all arrays from this request are released.
        with self._lock:
            return self._get(selection[0]).request(path)


def main():
    parser = argparse.ArgumentParser(description="Inspect the frozen Google HDR+ crops")
    parser.add_argument("--port", type=int, default=8766, help="Loopback port (0 picks a free port)")
    parser.add_argument("--open", action="store_true", help="Open the default browser")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    with make_server(RealWorkbench(), args.port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"NightBurst · Google HDR+ · {url} · Ctrl+C to stop", flush=True)
        if args.open:
            import webbrowser
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
