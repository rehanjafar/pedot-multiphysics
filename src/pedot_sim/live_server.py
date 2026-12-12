"""Loopback-only research viewer. Explicit routes; no general filesystem server."""

from __future__ import annotations

from dataclasses import asdict
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
import json
import mimetypes
from urllib.parse import urlsplit, parse_qs, unquote
import webbrowser

from plotly.offline import get_plotlyjs

from .dendrites import DendriteConfig
from .live import LiveManager, encode_json
from .literature import load_reference_tables

CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; worker-src blob:; "
    "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)


class LiveHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, manager, port=8765):
        self.manager = manager
        self.plotly = get_plotlyjs().encode()
        super().__init__(("127.0.0.1", port), LiveHandler)


class LiveHandler(BaseHTTPRequestHandler):
    server_version = "PEDOT-Local"

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, fmt, *args):
        pass

    def _reply(
        self,
        code,
        payload,
        content_type="application/json; charset=utf-8",
        download=None,
        artifact=False,
    ):
        if not isinstance(payload, bytes):
            payload = encode_json(payload)
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        # Scientific HTML exports contain Plotly inline scripts. Give them an
        # opaque sandbox origin so they cannot read the control token or mutate
        # live runs, while allowing their local charts to execute offline.
        artifact_csp = (
            "sandbox allow-scripts allow-downloads; default-src 'self'; "
            "script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
            "font-src 'self' data:; connect-src 'none'; object-src 'none'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
        )
        self.send_header("Content-Security-Policy", artifact_csp if artifact else CSP)
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="' + download + '"')
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _origin_valid(self, mutation=False):
        host = self.headers.get("Host", "")
        allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        origin = self.headers.get("Origin")
        return host in allowed and (
            origin == "http://" + host if mutation else origin in (None, "http://" + host)
        )

    def _path(self):
        raw = urlsplit(self.path)
        return unquote(raw.path), parse_qs(raw.query, strict_parsing=True)

    def do_GET(self):
        if not self._origin_valid():
            return self._reply(403, {"error": "This viewer only accepts its own local origin"})
        try:
            path, query = self._path()
            manager = self.server.manager
            resources = {"/": "index.html", "/app.js": "app.js", "/app.css": "app.css"}
            if path in resources:
                name = resources[path]
                kind = {
                    "index.html": "text/html",
                    "app.js": "text/javascript",
                    "app.css": "text/css",
                }[name]
                return self._reply(
                    200,
                    files("pedot_sim").joinpath("web", name).read_bytes(),
                    kind + "; charset=utf-8",
                )
            if path == "/api/example":
                return self._reply(200, files("pedot_sim").joinpath("web", "example.json").read_bytes())
            if path == "/plotly.min.js":
                return self._reply(200, self.server.plotly, "text/javascript; charset=utf-8")
            if path == "/api/bootstrap":
                return self._reply(
                    200,
                    {
                        "token": manager.token,
                        "defaults": asdict(DendriteConfig()),
                        "viewer_provenance": manager.provenance,
                        "runs": manager.summaries(),
                        "model": "Directly driven wires · uncalibrated 2D aggregate model",
                    },
                )
            if path == "/api/runs":
                return self._reply(200, {"runs": manager.summaries()})
            if path == "/api/reference":
                tables, metadata = load_reference_tables()
                selected = {
                    name: df.to_dict(orient="records")
                    for name, df in tables.items()
                    if name in ("amplitude_morphology", "frequency_morphology", "offset_morphology")
                }
                return self._reply(200, {"tables": selected, "metadata": metadata})
            parts = path.strip("/").split("/")
            if len(parts) == 3 and parts[:2] == ["api", "runs"]:
                run = manager.get(parts[2])
                after = int(query.get("after", ["-1"])[0])
                frame = int(query["frame"][0]) if "frame" in query else None
                if frame is not None and frame < 0:
                    raise ValueError("Frame index must be nonnegative")
                return self._reply(200, run.update(after, frame))
            if len(parts) >= 4 and parts[:2] == ["api", "artifacts"]:
                run = manager.get(parts[2])
                category, *tail = parts[3:]
                if not tail or any(v in ("", ".", "..") or v.startswith(".") for v in tail):
                    raise ValueError("Invalid artifact path")
                if category == "recording":
                    base = run.root
                elif category == "results":
                    base = manager.root / run.state["output_path"]
                else:
                    raise ValueError("Unknown artifact category")
                target = base.joinpath(*tail).resolve()
                if not target.is_relative_to(base.resolve()) or not target.is_relative_to(
                    manager.root
                ):
                    raise ValueError("Artifact path escapes this session")
                if not target.is_file():
                    raise KeyError("Artifact is not available yet")
                allowed = {
                    ".json",
                    ".jsonl",
                    ".csv",
                    ".npz",
                    ".png",
                    ".svg",
                    ".html",
                    ".js",
                    ".obj",
                    ".gz",
                    ".gif",
                }
                if target.suffix not in allowed:
                    raise ValueError("This artifact type is not available")
                mime = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                download = target.name if target.suffix in (".csv", ".npz", ".obj", ".gz") else None
                return self._reply(200, target.read_bytes(), mime, download, artifact=True)
            return self._reply(404, {"error": "Unknown endpoint"})
        except (ValueError, TypeError) as exc:
            return self._reply(400, {"error": str(exc)})
        except KeyError as exc:
            return self._reply(404, {"error": str(exc)})
        except Exception:
            return self._reply(
                500, {"error": "Could not read the requested data; inspect the local session files"}
            )

    def do_POST(self):
        if not self._origin_valid(mutation=True) or not hmac.compare_digest(
            self.headers.get("X-Pedot-Token", ""), self.server.manager.token
        ):
            return self._reply(403, {"error": "A same-origin session token is required"})
        try:
            if (
                self.headers.get("Transfer-Encoding")
                or self.headers.get_content_type() != "application/json"
            ):
                raise ValueError("A length-delimited JSON body is required")
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("Request body must contain between 1 and 65536 bytes")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("Incomplete JSON request")

            def reject_constant(value):
                raise ValueError(f"Nonfinite JSON value: {value}")

            payload = json.loads(body, parse_constant=reject_constant)
            if not isinstance(payload, dict):
                raise ValueError("A JSON object is required")
            path, query = self._path()
            if query:
                raise ValueError("Control endpoints do not accept query parameters")
            if path == "/api/runs":
                if set(payload) != {"config"}:
                    raise ValueError("Provide only the configuration object")
                run = self.server.manager.start(payload["config"])
                return self._reply(201, run.summary())
            parts = path.strip("/").split("/")
            if (
                len(parts) == 4
                and parts[:2] == ["api", "runs"]
                and parts[3] in ("pause", "resume", "cancel")
            ):
                if payload:
                    raise ValueError("Control command body must be empty")
                run = self.server.manager.get(parts[2])
                run.command(parts[3])
                return self._reply(200, run.summary())
            return self._reply(404, {"error": "Unknown endpoint"})
        except (ValueError, TypeError) as exc:
            return self._reply(400, {"error": str(exc)})
        except RuntimeError as exc:
            return self._reply(409, {"error": str(exc)})
        except KeyError as exc:
            return self._reply(404, {"error": str(exc)})
        except Exception:
            return self._reply(
                500, {"error": "Could not execute the request; inspect the local session files"}
            )


def serve_live(output_base, port=8765, open_browser=False):
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("Port must be an integer from 0 to 65535")
    manager = LiveManager(output_base)
    try:
        server = LiveHTTPServer(manager, port)
    except Exception:
        manager.close()
        raise
    url = f"http://127.0.0.1:{server.server_port}/"
    print("PEDOT live research viewer: " + url, flush=True)
    print("Local only. Stop with Ctrl+C; numerical history is retained.", flush=True)
    try:
        if open_browser:
            try:
                if not webbrowser.open(url):
                    print("Open the local address above in your browser.", flush=True)
            except (webbrowser.Error, OSError):
                print("Browser unavailable. Open the local address above manually.", flush=True)
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        manager.close()
