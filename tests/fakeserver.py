"""A local HTTP server whose reply is whatever a function says, to stand in for a model server or a source of sessions in tests."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer


@contextmanager
def serve(respond):
    """`respond(path, headers, body) -> (status, payload)`; yields (base url, list of what was received). A GET has body None;
    a status in the 300s needs `payload["location"]`."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, body):
            seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
            status, payload = respond(self.path, self.headers, body)
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Onism-Simulated", "1")  # a test double says so; check-quality then marks its results SIMULATED
            if 300 <= status < 400:
                self.send_header("Location", payload["location"])
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            self._answer(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

        def do_GET(self):
            self._answer(None)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("localhost", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://localhost:{httpd.server_address[1]}", seen
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join()
