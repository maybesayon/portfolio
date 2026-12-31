"""Shows the portfolio on this computer only:  python3 serve.py [port]   then open http://localhost:5174

Two things Python's own server does not do: browsers always ask whether a file has changed (so an update shows at once),
and videos can be sent in parts (Safari needs that to play them, and skipping ahead needs it everywhere)."""
import http.server, os, re, sys

class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache'); self.send_header('Accept-Ranges', 'bytes'); super().end_headers()

    def send_head(self):
        m = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range', '')); path = self.translate_path(self.path); self.left = None
        if not m or not any(m.groups()) or not os.path.isfile(path): return super().send_head()
        size = os.path.getsize(path); a, b = m.groups(); start = int(a) if a else max(0, size - int(b)); end = min(int(b), size - 1) if a and b else size - 1
        if start > end: self.send_response(416); self.send_header('Content-Range', f'bytes */{size}'); self.send_header('Content-Length', '0'); self.end_headers(); return None
        f = open(path, 'rb'); f.seek(start); self.left = end - start + 1; self.send_response(206); self.send_header('Content-Type', self.guess_type(path))
        self.send_header('Content-Range', f'bytes {start}-{end}/{size}'); self.send_header('Content-Length', str(self.left)); self.end_headers(); return f

    def copyfile(self, src, out):
        try:
            if self.left is None: return super().copyfile(src, out)
            while self.left > 0 and (b := src.read(min(65536, self.left))): out.write(b); self.left -= len(b)
        except (BrokenPipeError, ConnectionResetError): pass  # the browser had enough

class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 64  # the page asks for many files at once, and the default queue of 5 turns some away

if __name__ == '__main__':
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'world')); port = int(sys.argv[1]) if len(sys.argv) > 1 else 5174
    print(f'http://localhost:{port}', flush=True); Server(('127.0.0.1', port), Handler).serve_forever()
