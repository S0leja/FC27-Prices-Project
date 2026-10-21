"""Local sink: the browser-side crawler POSTs scraped rows here; appended to data/raw_futbin.jsonl."""
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

OUT = sys.argv[1] if len(sys.argv) > 1 else "data/raw_futbin.jsonl"

class H(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
    def do_OPTIONS(self):
        self.send_response(204); self._cors(); self.end_headers()
    def do_GET(self):  # sink page: reads window.name (survives cross-site navigation) and POSTs it here
        page = b"<script>fetch('/',{method:'POST',body:window.name}).then(()=>document.title='saved '+window.name.length)</script>"
        self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers(); self.wfile.write(page)
    def do_POST(self):
        rows = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(OUT, "a") as f:
            for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.send_response(200); self._cors(); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass

HTTPServer(("127.0.0.1", 8765), H).serve_forever()
