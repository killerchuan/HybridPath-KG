from __future__ import annotations

import argparse
import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .service import ReasoningService


class HybridPathHandler(BaseHTTPRequestHandler):
    server_version = "HybridPathKG/1.0"

    @property
    def service(self) -> ReasoningService:
        return self.server.service  # type: ignore[attr-defined]

    @property
    def static_dir(self) -> Path:
        return self.server.static_dir  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args) -> None:
        print(f"[web] {self.address_string()} {fmt % args}")

    def _json(self, payload: dict | list, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type + ("; charset=utf-8" if content_type.startswith("text/") or content_type.endswith("javascript") else ""))
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/health":
            self._json(self.service.health())
        elif parsed.path == "/api/examples":
            limit = int(parse_qs(parsed.query).get("limit", ["8"])[0])
            self._json({"examples": self.service.examples(limit)})
        elif parsed.path == "/api/graph":
            self._json({"stats": self.service.graph.stats(), "graph": self.service.graph.to_dict()})
        elif parsed.path in {"/", "/index.html"}:
            self._file(self.static_dir / "index.html")
        elif parsed.path.startswith("/static/"):
            relative = parsed.path[len("/static/") :]
            candidate = (self.static_dir / relative).resolve()
            if self.static_dir.resolve() not in candidate.parents and candidate != self.static_dir.resolve():
                self.send_error(HTTPStatus.FORBIDDEN)
            else:
                self._file(candidate)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/reason":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 1_000_000:
                raise ValueError("请求体为空或过大")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            for key in ("source", "target", "question"):
                if not payload.get(key):
                    raise ValueError(f"缺少字段: {key}")
            result = self.service.reason(payload)
            self._json(result)
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._json({"error": str(exc)}, status=400)
        except Exception as exc:  # pragma: no cover - defensive server boundary
            self._json({"error": f"推理服务异常: {exc}"}, status=500)


def make_server(root: str | Path, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    service = ReasoningService(root)
    server = ThreadingHTTPServer((host, port), HybridPathHandler)
    server.service = service  # type: ignore[attr-defined]
    server.static_dir = Path(root) / "web" / "static"  # type: ignore[attr-defined]
    return server


def main(root: str | Path, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = make_server(root, host, port)
    print(f"HybridPath-KG 已启动: http://{host}:{port}")
    print("按 Ctrl+C 停止服务")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务…")
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    args = parser.parse_args()
    main(args.root, args.host, args.port)
