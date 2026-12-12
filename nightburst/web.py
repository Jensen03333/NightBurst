"""Small loopback-only, read-only inspection server with bounded RAM and no telemetry."""
from __future__ import annotations

import json
import logging
import math
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from .pipeline import METHODS, Pipeline, frame_ids
from .sensor import offsets, pack, unpack

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {"/": ("index.html", "text/html"), "/index.html": ("index.html", "text/html"),
          "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}


def png(rgb):
    ok, data = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError("PNG encoding failed")
    return data.tobytes()


def _stripe(rgb, y, start, stop):
    if rgb is None:
        return None
    return (rgb[y, start:stop].astype(float) @ [0.2126, 0.7152, 0.0722]).round(2).tolist()


class Inspector:
    def __init__(self, capture, *, points, title, clean=None):
        self.pipeline = Pipeline(capture)
        self.c = capture
        n, h, w = capture.dn.shape
        self.meta = dict(width=w, height=h, frames=n, ref=capture.ref, scene=title,
                         source=capture.metadata.get("source", "local"), points=points,
                         methods=list(METHODS))
        self.truth = None if clean is None else capture.render(pack(clean, capture.cfa, capture.origin))
        self._renders = OrderedDict()
        self._last = (None, None)
        self.lock = Lock()
        self.phases = offsets(self.c.cfa, self.c.origin)

    def _result(self, method, count, tau):
        key = (method, count, tau)
        if self._last[0] != key:
            self._last = key, self.pipeline.result(method, count, tau)
        return self._last[1]

    def rgb(self, method, count, tau, frame=0):
        if method in ("E0", "E1"):
            count = 1
        if method not in ("E1", "E5", "E6", "E7", "neff", "diff"):
            tau = 2.5
        key = (method, count, tau, frame)
        if key not in self._renders:
            if method == "aligned":
                rgb = self.c.render(self.pipeline.geometry("E7")["values"][frame])
            elif method == "neff":
                r = self._result("E7", count, tau)
                level = unpack(r["neff"], self.c.cfa, self.c.origin) * (255.0 / self.pipeline.n)
                rgb = cv2.applyColorMap(level.clip(0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1]
            elif method == "diff":
                if self.truth is None:
                    raise ValueError("No ground truth for this scene")
                rgb = np.clip(4 * cv2.absdiff(self.rgb("E7", count, tau), self.truth).astype(float), 0, 255).astype(np.uint8)
            else:
                rgb = self.c.render(self._result(method, count, tau)["image"])
            self._renders[key] = rgb
            if len(self._renders) > 14:
                self._renders.popitem(last=False)
        self._renders.move_to_end(key)
        return self._renders[key]

    def pixel(self, method, count, tau, x, y):
        if not 0 <= x < self.meta["width"] or not 0 <= y < self.meta["height"]:
            raise ValueError("Pixel outside image")
        channel = self.phases.index((y % 2, x % 2))
        k = (y // 2, x // 2, channel)
        geom = self.pipeline.geometry(method)
        selected = frame_ids(self.pipeline.n, self.c.ref, 1 if method in ("E0", "E1") else count)
        lo, hi = max(0, x - 52), min(self.meta["width"], x + 53)
        profile = {"x": list(range(lo, hi)), "truth": _stripe(self.truth, y, lo, hi)}
        for label, name in (("single", "E0"), ("average", "E2"), ("result", method)):
            profile[label] = _stripe(self.rgb(name, count, tau), y, lo, hi)
        result = self._result(method, count, tau)
        rows = []
        for i in range(self.pipeline.n):
            p = (i,) + k
            rows.append(dict(frame=i, value=float(geom["values"][p]),
                             variance=float(geom["variance"][p]), z=float(result["z"][p]),
                             weight=float(result["weights"][p]), fb=float(geom["fb"][p[:-1]]),
                             valid=bool(geom["valid"][p]), selected=i in selected))
        return dict(x=x, y=y, channel=("R", "Gr", "Gb", "B")[channel],
                    neff=float(result["neff"][k]), fallback=bool(result["fallback"][k]),
                    invalid=bool(result["invalid"][k]), output=float(result["image"][k]),
                    rows=rows, profile=profile)

    def request(self, path):
        url = urlsplit(path)
        if url.path in ASSETS:
            name, mime = ASSETS[url.path]
            return mime + "; charset=utf-8", (ROOT / "demo" / name).read_bytes()
        if url.path == "/report":
            local_report = ROOT / "results/pilot/report.html"
            if not local_report.exists():
                hint = "<meta charset=utf-8><p>还没有评测结果。请在项目目录运行 <code>run.bat evaluate</code> 后刷新。</p>"
                return "text/html; charset=utf-8", hint.encode()
            return "text/html; charset=utf-8", local_report.read_bytes()
        if url.path == "/api/meta":
            return _json(self.meta)
        if url.path not in ("/api/image", "/api/pixel"):
            raise FileNotFoundError
        options = parse_qs(url.query, max_num_fields=8)
        def get(key, default):
            return options.get(key, [default])[0]
        method = get("method", "E7")
        count, tau = int(get("count", self.pipeline.n)), float(get("tau", 1.0))
        if not 1 <= count <= self.pipeline.n or not math.isfinite(tau) or not 0.5 <= tau <= 6:
            raise ValueError("Count or threshold out of range")
        # The HTTP server is threaded for browser keep-alive. Only one worker
        # computes arrays at a time to enforce the local working-set budget.
        with self.lock:
            if url.path == "/api/image":
                frame = int(get("frame", 0))
                if method not in (*METHODS, "aligned", "neff", "diff") or not 0 <= frame < self.pipeline.n:
                    raise ValueError("Unknown image or frame")
                return "image/png", png(self.rgb(method, count, tau, frame))
            if method not in METHODS:
                raise ValueError("Unknown method")
            return _json(self.pixel(method, count, tau, int(get("x", -1)), int(get("y", -1))))


def _json(data):
    return "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False, allow_nan=False).encode()


def make_server(inspector, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            try:
                mime, body = inspector.request(self.path)
                self.send_response(200)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except FileNotFoundError:
                self.send_error(404)
            except (ValueError, OverflowError):
                self.send_error(400, "Invalid parameters")
            except (BrokenPipeError, ConnectionError):
                pass
            except Exception:
                logging.exception("Request failed")
                self.send_error(500)

        def log_message(self, fmt, *args):
            logging.debug(fmt, *args)
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def demo_inspector():
    from .synthetic import example
    capture, scene = example()
    points = {key: list(map(int, scene["points"][key])) for key in ("wall", "motion", "sign")}
    return Inspector(capture, points=points, title="夜景街口 · NIGHT MART",
                     clean=scene["clean"][capture.ref])
