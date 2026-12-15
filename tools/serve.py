#!/usr/bin/env python3
"""
Server lokal untuk aplikasi ini (mis. di laptop stasiun darat USV).

    python tools/serve.py            # http://localhost:8000
    python tools/serve.py --port 9000

Mengapa lewat localhost:
  - Browser menganggap http://localhost sebagai konteks aman, jadi kamera dan GPS boleh dipakai tanpa HTTPS.
  - Halaman http://localhost boleh membuka stream USV di http://192.168.x.x (tidak ada blokir mixed content,
    yang akan terjadi jika aplikasi dihosting di https://).

Server ini juga mengirim header isolasi (COOP/COEP) agar ONNX Runtime bisa memakai beberapa thread,
dan melayani .wasm/.mjs dengan MIME yang benar.
Untuk akses dari ponsel lewat jaringan, gunakan hosting HTTPS (lihat README), karena kamera ponsel
tidak bisa dipakai di http://192.168.x.x.
"""
import argparse
import functools
import mimetypes
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/manifest+json", ".webmanifest")


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    handler = functools.partial(Handler, directory=str(root))
    with ThreadingHTTPServer((args.host, args.port), handler) as srv:
        print(f"Aplikasi berjalan di http://localhost:{args.port}  (Ctrl+C untuk berhenti)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nBerhenti.")


if __name__ == "__main__":
    main()
