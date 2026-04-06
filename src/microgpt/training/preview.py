"""HTML preview server for live loss chart."""

from __future__ import annotations

import http.server
import os
import threading
import webbrowser
from functools import partial
from pathlib import Path
from urllib.parse import quote

REPO_ROOT = Path(__file__).resolve().parents[3]


class HtmlPreviewServer:
    """Serve and optionally open an HTML file for live preview."""

    def __init__(self, html_path: str, auto_open: bool = True):
        self.html_path = Path(html_path).resolve()
        self.auto_open = auto_open
        self.httpd = None
        self.thread = None
        self.url = None

    def start(self):
        rel = self.html_path.relative_to(REPO_ROOT).as_posix()

        class QuietHandler(http.server.SimpleHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path in ("", "/"):
                    self.send_response(302)
                    self.send_header("Location", f"/{rel}")
                    self.end_headers()
                    return
                if self.path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return
                return super().do_GET()

            def log_message(self, format, *args):  # noqa: A003
                return

        handler = partial(QuietHandler, directory=str(REPO_ROOT))
        preferred_port = int(os.environ.get("MICROGPT_PREVIEW_PORT", "8000"))
        try:
            self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", preferred_port), handler)
        except OSError:
            self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}/{quote(rel, safe='/')}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        print(f"html preview: {self.url}", flush=True)

        if self.auto_open:
            try:
                webbrowser.open(self.url)
            except Exception:
                pass

    def stop(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
