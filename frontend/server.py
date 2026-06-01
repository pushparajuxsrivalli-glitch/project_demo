"""
MediGraph AI — Frontend Server
Serves the HTML frontend on port 5801 (same port as Streamlit default).
Run with: python frontend/server.py
"""

import http.server
import socketserver
import os

PORT = 5801
FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))


class CORSHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=FRONTEND_DIR, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def log_message(self, fmt, *args):
        pass  # Silence default logs; swap for print() if needed.


if __name__ == "__main__":
    with socketserver.TCPServer(("", PORT), CORSHandler) as httpd:
        print(f"MediGraph AI frontend → http://localhost:{PORT}")
        httpd.serve_forever()
