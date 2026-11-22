"""Local web front end for the interactive TAPay graph (standard library HTTP)."""
import argparse
import contextlib
import json
import os
import re
import subprocess
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "web"
CATALOG = json.loads((ROOT / "shop.json").read_text("utf8"))["environment"]["market"]["product_catalog"]
ASSETS = {"/": ("index.html", "text/html"), "/app.css": ("app.css", "text/css"), "/app.js": ("app.js", "text/javascript")}


def worker(args):
    from console_io import Console
    from pay import run

    pipe = sys.stdout
    emit_lock = threading.Lock()

    def publish(kind, **data):
        with emit_lock:
            print(json.dumps({"kind": kind, **data}, ensure_ascii=False), file=pipe, flush=True)

    class BrowserConsole(Console):
        def emit(self, role, kind, text, **data):
            with self.lock:
                row = super().emit(role, kind, text, **data)
                publish("event", row=row)
                return row

        def ask(self, prompt, stage=None):
            publish("prompt", stage=stage, prompt=prompt, branch=self.tag)
            line = sys.stdin.readline()
            if not line:
                raise EOFError
            return json.loads(line).strip()

    folder = Path(args.sessions) / args.worker
    # Console creates the trace directory itself. Diagnostics stay outside the web routes.
    logpath = folder.with_suffix(".log")
    with logpath.open("x", encoding="utf8") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            return run(SimpleNamespace(config=args.config, output=folder, no_color=True, resume=None, round_limit=60), BrowserConsole) or 0
        except (KeyboardInterrupt, EOFError):
            return 0
        except Exception as exc:
            import traceback
            traceback.print_exc()
            publish("error", message="运行中断（" + type(exc).__name__ + "）。可在会话日志中查看原因。")
            return 1


class Session:
    def __init__(self, key, text, config, sessions):
        self.key = key
        self.lock = threading.RLock()
        self.rows = []
        self.prompt = None
        self.ticket = 0
        self.status = "running"
        self.error = ""
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-u", "-X", "utf8", str(Path(__file__).resolve()),
             "--worker", key, "--config", config, "--sessions", str(sessions)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf8", cwd=ROOT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        threading.Thread(target=self.read_worker, args=(text,), daemon=True).start()

    def write(self, text):
        self.process.stdin.write(json.dumps(text, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def read_worker(self, first):
        try:
            for line in self.process.stdout:
                packet = json.loads(line)
                with self.lock:
                    if self.status == "stopped":
                        break
                    kind = packet["kind"]
                    if kind == "event":
                        self.rows.append(packet["row"])
                    elif kind == "prompt":
                        if packet["stage"] == "initial" and first is not None:
                            self.write(first)
                            first = None
                        else:
                            self.ticket += 1
                            self.prompt = {**packet, "ticket": self.ticket}
                    elif kind == "error":
                        self.error = packet["message"]
        except (OSError, ValueError):
            with self.lock:
                self.error = "运行连接中断。可查看本地会话日志。"
            if self.process.poll() is None:
                self.process.terminate()
        finally:
            result = self.process.wait()
            self.process.stdout.close()
            self.process.stdin.close()
            with self.lock:
                self.prompt = None
                if self.status != "stopped":
                    self.status = "ended" if result == 0 else "failed"
                    if result and not self.error:
                        self.error = "本次运行提前结束。请查看最后一个事件或本地会话日志。"

    def reply(self, ticket, text):
        with self.lock:
            if not self.prompt or ticket != self.ticket or self.status != "running":
                raise ValueError("该输入已处理，请等待当前步骤。")
            self.write(text)
            self.prompt = None

    def snapshot(self, after):
        with self.lock:
            return dict(id=self.key, status=self.status, error=self.error, prompt=self.prompt, rows=self.rows[after:])

    def stop(self):
        with self.lock:
            if self.process.poll() is None:
                self.process.terminate()
                self.status = "stopped"
                self.prompt = None


class Service(ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, addr, config, sessions):
        from pay import team_layout
        super().__init__(addr, Handler)
        self.config, self.folder = config, sessions
        self.supervisors = {name: sorted(members) for name, members in team_layout().supervisors.items()}
        self.sessions = {}
        self.lock = threading.Lock()

    def close_workers(self):
        for session in list(self.sessions.values()):
            session.stop()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def output(self, status, body, ctype):
        self.send_response(status)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (ConnectionError, OSError):
            pass

    def send_json(self, data, status=200):
        self.output(status, json.dumps(data, ensure_ascii=False).encode(), "application/json")

    def local(self):
        port = self.server.server_port
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def do_GET(self):
        if not self.local():
            return self.send_json({"error": "仅限本机访问"}, 403)
        u = urlsplit(self.path)
        if u.path in ASSETS:
            name, mime = ASSETS[u.path]
            return self.output(200, (STATIC / name).read_bytes(), mime)
        if u.path == "/api/shop":
            return self.send_json({"service": "tapay-live-web", "supervisors": self.server.supervisors,
                                   "catalog": [{k: p[k] for k in ("brand","sku","title","price_usd","coupon_usd")} for p in CATALOG]})
        if u.path == "/api/trace":
            query = parse_qs(u.query)
            key = query.get("id", [""])[0]
            if key == "coffee-order":
                path = ROOT / "examples" / "coffee-order.jsonl"
            elif re.fullmatch(r"[a-f0-9]{32}", key):
                path = self.server.folder / key / "events.jsonl"
            else:
                return self.send_json({"error": "找不到会话"}, 404)
            if path.is_file():
                try:
                    offset = max(0, int(query.get("after", [0])[0]))
                except ValueError:
                    return self.send_json({"error": "无效游标"}, 400)
                with path.open(encoding="utf8") as stream:
                    rows = [json.loads(line) for idx, line in enumerate(stream)
                            if idx >= offset and line.endswith("\n")]
                return self.send_json(dict(id=key, status="archived", prompt=None, error="", rows=rows))
        if u.path == "/api/state":
            query = parse_qs(u.query)
            sess = self.server.sessions.get(query.get("id", [""])[0])
            if sess is not None:
                try:
                    offset = max(0, int(query.get("after", [0])[0]))
                except ValueError:
                    return self.send_json({"error": "无效游标"}, 400)
                return self.send_json(sess.snapshot(offset))
        return self.send_json({"error": "找不到会话或页面"}, 404)

    def do_POST(self):
        if not self.local() or self.headers.get("Origin") not in (None, "http://" + self.headers["Host"]):
            return self.send_json({"error": "仅限本机页面操作"}, 403)
        if self.headers.get_content_type() != "application/json":
            return self.send_json({"error": "需要 JSON 请求"}, 415)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 1 <= size <= 20000:
                raise ValueError
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError
            key, text = data.get("id"), data.get("text", "")
            if not isinstance(key,str) or not re.fullmatch(r"[a-f0-9]{32}",key) or not isinstance(text,str) or len(text)>4000:
                raise ValueError
        except (ValueError, TypeError):
            return self.send_json({"error": "无效的会话或输入"}, 400)
        service = self.server
        with service.lock:
            session = service.sessions.get(key)
            if self.path == "/api/start":
                if not text.strip() or text.startswith("/"):
                    return self.send_json({"error": "请先输入购买委托"}, 400)
                if session is None:
                    if (service.folder/key).exists() or (service.folder/key).with_suffix(".log").exists():
                        return self.send_json({"error": "此会话已归档，请开始新会话"}, 409)
                    session = Session(key, text, service.config, service.folder)
                    service.sessions[key] = session
                return self.send_json({"ok": True})
        if session is None:
            return self.send_json({"error": "会话已结束"}, 404)
        try:
            if self.path == "/api/input":
                session.reply(data.get("ticket"), text)
            elif self.path == "/api/stop":
                session.stop()
            else:
                return self.send_json({"error": "未知操作"}, 404)
        except (ValueError, OSError) as exc:
            return self.send_json({"error": str(exc)}, HTTPStatus.CONFLICT)
        self.send_json({"ok": True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8769)
    parser.add_argument("--config", default=os.environ.get("TAPAY_LLM_CONFIG", str(ROOT/"config/llm.ini")))
    parser.add_argument("--sessions", type=Path, default=ROOT / "web-sessions")
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args)
    url = f"http://127.0.0.1:{args.port}"
    if args.open:
        try:
            with urlopen(url+"/api/shop",timeout=1) as response:
                if json.load(response).get("service") == "tapay-live-web":
                    webbrowser.open(url)
                    return 0
        except (OSError, ValueError):
            pass
    if not Path(args.config).is_file():
        parser.error("请使用 --config 指定本机模型配置")
    args.sessions.mkdir(parents=True, exist_ok=True)
    server = Service(("127.0.0.1", args.port), str(Path(args.config).resolve()), args.sessions.resolve())
    print("TAPay  " + url, flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.close_workers()
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
