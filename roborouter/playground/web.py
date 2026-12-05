import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from ..poke import ProviderError
from .bench import Bench


def serve(port):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json"):
            data = json.dumps(body).encode() if kind == "application/json" else body
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(data)

        def local_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self.local_host():
                return self.reply(403, {"error": "Use the printed loopback address."})
            if self.path == "/":
                return self.reply(200, Path(__file__).with_name("index.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/state":
                return self.reply(200, bench.view())
            self.reply(404, {})

        def do_POST(self):
            if not self.local_host() or self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}":
                return self.reply(403, {})
            if self.headers.get_content_type() != "application/json":
                return self.reply(415, {})
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 8192:
                    return self.reply(413, {})
                args = json.loads(self.rfile.read(length))
                if not isinstance(args, dict) or args.get("version") != bench.version:
                    return self.reply(409, {"error": "Scene changed. Refresh before continuing."})
                if self.path == "/step":
                    bench.step(args.get("mode"), args.get("prompt"))
                elif self.path == "/reset":
                    bench.reset(args.get("seed"))
                elif self.path == "/stop":
                    bench.stop()
                else:
                    return self.reply(404, {})
            except ProviderError as error:
                return self.reply(error.status, {"error": error.code})
            except (ValueError, TypeError):
                return self.reply(422, {"error": "Invalid operation. Check your settings or reset the scene."})
            self.reply(200, bench.view())

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        bench = Bench()
        try:
            print(f"RoboRouter Playground: http://127.0.0.1:{server.server_port}", flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            bench.close()
