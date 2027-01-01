#!/usr/bin/env python3
"""HFSS-Optimizer v2.0 local Web dashboard server (pure stdlib HTTP, zero FastAPI/CDN).

Strictly binds to `127.0.0.1` with Origin checks (no CORS wildcard).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
WEB_DIR = HERE / "web"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hfss_opt import __version__
from hfss_opt.aedt_parser import inspect_aedt_file
from hfss_opt.algorithms import list_algorithms, recommend_algorithm, validate_config
from hfss_opt.hfss_backend import probe_environment
from hfss_opt.runner import OptimizationManager
from hfss_opt.templates import list_templates

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
MANAGER = OptimizationManager()


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _check_origin(self) -> bool:
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return True
        parsed = urlparse(origin)
        return parsed.hostname in ("127.0.0.1", "localhost", "::1")

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        if length > 4 * 1024 * 1024:
            raise ValueError("Payload too large")
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)
        if path in ("/", "/index.html"):
            fp = WEB_DIR / "index.html"
            if not fp.is_file():
                self._send_json({"error": "index.html missing"}, status=404)
                return
            raw = fp.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if path == "/api/health":
            self._send_json({"ok": True, "plugin": "hfss-optimizer", "version": __version__, "running": MANAGER.is_running()})
            return
        if path == "/api/env":
            exe = (qs.get("exe") or [""])[0]
            self._send_json(probe_environment(exe))
            return
        if path == "/api/algorithms":
            self._send_json({"ok": True, "algorithms": list_algorithms()})
            return
        if path == "/api/templates":
            self._send_json({"ok": True, "templates": list_templates()})
            return
        if path == "/api/status":
            rid = (qs.get("run_id") or [""])[0]
            self._send_json({"ok": True, **MANAGER.get_status(run_id=rid)})
            return
        if path == "/api/runs":
            self._send_json({"ok": True, "runs": MANAGER.list_runs(limit=40), "runs_dir": str(MANAGER.runs_dir)})
            return
        if path == "/api/results":
            rid = (qs.get("run_id") or [""])[0]
            self._send_json(MANAGER.get_run_results(rid))
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        if not self._check_origin():
            self._send_json({"error": "Forbidden origin"}, status=403)
            return
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/inspect":
                self._send_json(inspect_aedt_file(str(body.get("project_path") or "")))
                return
            if path == "/api/recommend":
                self._send_json({"ok": True, **recommend_algorithm(body)})
                return
            if path == "/api/validate":
                errs = validate_config(body)
                self._send_json({"ok": not errs, "valid": not errs, "errors": errs})
                return
            if path == "/api/start":
                self._send_json({"ok": True, **MANAGER.start(body, wait=False)})
                return
            if path == "/api/stop":
                self._send_json(MANAGER.stop(run_id=str(body.get("run_id") or "")))
                return
            if path == "/api/shutdown":
                MANAGER.stop()
                self._send_json({"ok": True, "message": "shutting down"})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            self._send_json({"error": "Not found"}, status=404)
        except Exception as exc:
            self._send_json({"ok": False, "error": str(exc)}, status=400)


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    ap = argparse.ArgumentParser(description="HFSS-Optimizer v2.0 Web Dashboard")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), _Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"[HFSS-Optimizer] v{__version__} dashboard running at {url}")
    print(f"[HFSS-Optimizer] Run artifacts dir: {MANAGER.runs_dir}")
    if args.open:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        MANAGER.stop()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
