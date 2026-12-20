# Serves benchmark/wasm and appends every POST to /result to a file: python3 -I serve.py PORT OUT.jsonl
import http.server, sys, pathlib
OUT = pathlib.Path(sys.argv[2])
class H(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        with OUT.open('ab') as f: f.write(body + b'\n')
        self.send_response(204); self.end_headers()
    def log_message(self, *a): pass
http.server.ThreadingHTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()
