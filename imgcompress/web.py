"""Browser front end: pick images, compress them, download the results.

    python3 -m imgcompress.web               # serves http://127.0.0.1:8000 and opens it
    imgcompress-web --port 9000 --no-browser

Standard library only. Each upload goes through ``compress_with_ceiling`` -
the same quality-then-ceiling path the CLI takes - in a pool of worker
processes, so several images compress in parallel. Nothing touches the disk:
the bytes come in with the request and go back out in the response.

API, for scripting:

    GET  /api/config     presets, formats and defaults, as JSON
    POST /api/compress   body: the raw image bytes (Content-Type
                         application/octet-stream or image/*)
                         query: name, preset, format, max_bytes (0 = no
                         ceiling), max_side, lossless=1
                         returns JSON, the image as ``data_uri``
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import signal
import sys
import threading
import time
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

from PIL import UnidentifiedImageError

from . import __version__
from .cli import human
from .core import compress_with_ceiling, output_path_for
from .options import DEFAULT_PRESET, PRESETS, Options

#: Largest upload accepted. Generous for any camera photo or scan, small
#: enough that a stray multi-gigabyte file is turned away before it is read.
MAX_UPLOAD = 64 * 1024 * 1024

#: Same default ceiling as the CLI's ``--max-bytes``.
DEFAULT_MAX_BYTES = 50 * 1024

FORMATS = ("keep", "auto", "jpeg", "png", "webp")

DEFAULT_PORT = 8000

_PAGE = Path(__file__).with_name("webui.html")


class BadRequest(ValueError):
    """Bad parameters from the client; reported as HTTP 400."""


def _one(query: Dict[str, List[str]], key: str, default: Optional[str] = None) -> Optional[str]:
    values = query.get(key)
    return values[-1] if values else default


def _int_param(query: Dict[str, List[str]], key: str, default: int) -> int:
    raw = _one(query, key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise BadRequest(f"{key} must be a whole number, got {raw!r}") from None


def options_from_query(query: Dict[str, List[str]]) -> Tuple[Options, int]:
    """Translate the request's query string into ``Options`` and a byte ceiling."""
    preset = _one(query, "preset", DEFAULT_PRESET)
    if preset not in PRESETS:
        raise BadRequest(f"unknown preset {preset!r}; one of {', '.join(PRESETS)}")

    fmt = _one(query, "format", "keep")
    if fmt not in FORMATS:
        raise BadRequest(f"unknown format {fmt!r}; one of {', '.join(FORMATS)}")

    max_bytes = _int_param(query, "max_bytes", DEFAULT_MAX_BYTES)
    if max_bytes < 0 or 0 < max_bytes < 1024:
        raise BadRequest("max_bytes must be 0 (no limit) or at least 1024")

    max_side = _int_param(query, "max_side", 0)
    if max_side < 0 or 0 < max_side < 16:
        raise BadRequest("max_side must be 0 (no limit) or at least 16")

    lossless = (_one(query, "lossless", "") or "").lower() in ("1", "true", "yes", "on")

    opts = Options(
        target_ssim=PRESETS[preset],
        out_format=fmt,
        max_side=max_side or None,
        png_lossless=lossless,
    )
    return opts, max_bytes


def _safe_name(name: str) -> str:
    """The bare file name the browser sent, with any directory part dropped."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1].strip()
    return base or "image"


def compress_upload(data: bytes, name: str, opts: Options, max_bytes: int) -> dict:
    """Compress one upload and describe the result. Runs in a worker process."""
    start = time.perf_counter()
    enc = compress_with_ceiling(data, opts, max_bytes)
    elapsed = time.perf_counter() - start
    out_name = output_path_for(Path(name), enc.fmt, None, None, "_compressed", False).name
    return {
        "name": name,
        "output_name": out_name,
        "original_bytes": enc.original_size,
        "compressed_bytes": enc.size,
        "saved_pct": round(enc.saved_pct, 2),
        "format": enc.fmt,
        "media_type": enc.media_type,
        "setting": enc.label,
        "width": enc.width,
        "height": enc.height,
        "ssim": round(enc.ssim, 5),
        # The worst-1% and banding guards were set aside for a size-limited
        # result, so they are not reported for one - same as the CLI.
        "ssim_low": None if enc.capped else round(enc.ssim_low, 5),
        "flat_err": None if enc.capped else round(enc.flat_err, 3),
        "met_target": enc.met_target,
        "size_limited": enc.capped,
        "kept_original": enc.label == "original kept",
        "note": enc.note,
        "seconds": round(elapsed, 2),
        "data_uri": enc.data_uri,
    }


class Compressor:
    """Runs ``compress_upload`` in a process pool, or inline when workers=0.

    A worker killed mid-job (out of memory on a huge scan, say) breaks the
    whole pool; it is replaced so that one bad upload does not take the
    server down with it.
    """

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self._pool: Optional[ProcessPoolExecutor] = None
        self._lock = threading.Lock()

    def _get_pool(self) -> ProcessPoolExecutor:
        with self._lock:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(max_workers=self.workers)
            return self._pool

    def run(self, data: bytes, name: str, opts: Options, max_bytes: int) -> dict:
        if self.workers <= 0:
            return compress_upload(data, name, opts, max_bytes)
        pool = self._get_pool()
        try:
            return pool.submit(compress_upload, data, name, opts, max_bytes).result()
        except BrokenProcessPool:
            with self._lock:
                if self._pool is pool:
                    self._pool = None
            pool.shutdown(wait=False)
            raise RuntimeError(
                "the worker compressing this image crashed, most likely out of "
                "memory; try a smaller image or set a max side"
            ) from None

    def close(self) -> None:
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False)


class Handler(BaseHTTPRequestHandler):
    server_version = f"imgcompress/{__version__}"
    protocol_version = "HTTP/1.1"

    # -- plumbing ----------------------------------------------------------

    @property
    def compressor(self) -> Compressor:
        return self.server.compressor  # type: ignore[attr-defined]

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"), "application/json")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def log_request(self, code="-", size="-") -> None:
        pass  # one summary line per image is printed instead; errors still log

    # -- routes ------------------------------------------------------------

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, _PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/config":
            self._json(HTTPStatus.OK, {
                "version": __version__,
                "presets": [{"name": k, "target": v} for k, v in PRESETS.items()],
                "default_preset": DEFAULT_PRESET,
                "formats": list(FORMATS),
                "default_max_bytes": DEFAULT_MAX_BYTES,
                "max_upload": MAX_UPLOAD,
                "workers": max(1, self.compressor.workers),
            })
        else:
            self._error(HTTPStatus.NOT_FOUND, "not found")

    def do_POST(self) -> None:
        url = urlsplit(self.path)
        if url.path != "/api/compress":
            self.close_connection = True
            self._error(HTTPStatus.NOT_FOUND, "not found")
            return

        # Anything the body is not read for leaves it in the socket, so those
        # replies close the connection rather than parse it as the next request.
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/octet-stream" and not ctype.startswith("image/"):
            # Requiring a non-"simple" type also means a page on another site
            # cannot make a browser post here without a CORS preflight, which
            # this server never grants.
            self.close_connection = True
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                        "send the raw image bytes as application/octet-stream or image/*")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.close_connection = True
            self._error(HTTPStatus.LENGTH_REQUIRED, "Content-Length is required")
            return
        if length > MAX_UPLOAD:
            self.close_connection = True
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                        f"upload is {human(length)}; the limit is {human(MAX_UPLOAD)}")
            return

        data = self.rfile.read(length) if length > 0 else b""
        if len(data) != length:
            self.close_connection = True
            self._error(HTTPStatus.BAD_REQUEST, "upload was cut short")
            return
        if not data:
            self._error(HTTPStatus.BAD_REQUEST, "empty upload")
            return

        query = parse_qs(url.query)
        name = _safe_name(_one(query, "name", "") or "")
        try:
            opts, max_bytes = options_from_query(query)
        except BadRequest as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
            return

        try:
            result = self.compressor.run(data, name, opts, max_bytes)
        except UnidentifiedImageError:
            # Pillow's own message names a BytesIO object, which helps nobody.
            self._error(HTTPStatus.UNPROCESSABLE_ENTITY,
                        f"{name} is not an image this tool can read; use JPEG, PNG or WebP")
            return
        except Exception as exc:  # noqa: BLE001 - a bad image is the client's problem, not ours
            self.log_message("%s: %s: %s", name, type(exc).__name__, exc)
            self._error(HTTPStatus.UNPROCESSABLE_ENTITY, f"{type(exc).__name__}: {exc}")
            return

        if not self.server.quiet:  # type: ignore[attr-defined]
            sys.stderr.write(
                f"  {name}  {human(result['original_bytes'])} -> {human(result['compressed_bytes'])}"
                f"  {result['saved_pct']:.1f}%  {result['format']} {result['setting']}"
                f"  ({result['seconds']:.1f}s)\n"
            )
        self._json(HTTPStatus.OK, result)

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - base-class signature
        if not self.server.quiet:  # type: ignore[attr-defined]
            super().log_message(format, *args)


def make_server(host: str, port: int, workers: int, quiet: bool = False) -> ThreadingHTTPServer:
    """Bind the server. ``workers=0`` compresses in the request thread."""
    server = ThreadingHTTPServer((host, port), Handler)
    server.compressor = Compressor(workers)  # type: ignore[attr-defined]
    server.quiet = quiet  # type: ignore[attr-defined]
    return server


def _bind(host: str, port: Optional[int], workers: int) -> ThreadingHTTPServer:
    """Bind the requested port, or the first free one near the default."""
    if port is not None:
        return make_server(host, port, workers)
    for candidate in range(DEFAULT_PORT, DEFAULT_PORT + 20):
        try:
            return make_server(host, candidate, workers)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    raise SystemExit(f"ports {DEFAULT_PORT}-{DEFAULT_PORT + 19} are all busy; pick one with --port")


def _interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="imgcompress-web",
        description="Serve a page for picking images and compressing them in the browser.",
    )
    p.add_argument("--host", default="127.0.0.1",
                   help="interface to listen on (default: %(default)s). 0.0.0.0 makes it "
                        "reachable from other devices on your network - with no login, "
                        "so only do that on a network you trust")
    p.add_argument("--port", type=int,
                   help=f"port to listen on (default: the first free one from {DEFAULT_PORT})")
    p.add_argument("-j", "--workers", type=int, default=0,
                   help="images compressed in parallel (default: auto)")
    p.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    args = p.parse_args(argv)

    workers = args.workers if args.workers > 0 else min(8, os.cpu_count() or 1)
    try:
        server = _bind(args.host, args.port, workers)
    except OSError as exc:
        print(f"cannot listen on {args.host}:{args.port}: {exc.strerror or exc}", file=sys.stderr)
        return 1

    shown_host = "127.0.0.1" if args.host in ("", "0.0.0.0", "::") else args.host
    url = f"http://{shown_host}:{server.server_port}/"
    # Flushed, so the URL shows up even when stdout is a pipe or a log file.
    print(f"imgcompress web UI: {url}   ({workers} worker(s), Ctrl+C to stop)", flush=True)
    if args.host in ("", "0.0.0.0", "::"):
        print("  listening on every interface - anyone on this network can use it", flush=True)

    # `kill` and process managers send SIGTERM. Python's default for it exits
    # on the spot and orphans the worker processes; route it through the same
    # clean shutdown as Ctrl+C instead.
    signal.signal(signal.SIGTERM, _interrupt)

    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped", flush=True)
    finally:
        server.server_close()
        server.compressor.close()  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    sys.exit(main())
