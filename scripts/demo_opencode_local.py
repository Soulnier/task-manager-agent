"""Проверка OpenCode без внешней модели: python scripts/demo_opencode_local.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        results = [m for m in request["messages"] if m["role"] == "tool"]
        if results:
            observed = json.dumps(results, ensure_ascii=False)
            if "mid" not in observed or "docs/tasks.md" not in observed:
                self.send_error(422, "Missing expected MCP tool result")
                return
            delta = {"role": "assistant", "content": "Средний приоритет: mid [tasks.md]."}
            finish = "stop"
        else:
            names = {t["function"]["name"] for t in request.get("tools", [])}
            if "docs_search_docs" not in names:
                self.send_error(422, "MCP search tool was not exposed")
                return
            delta = {"role": "assistant", "tool_calls": [{
                "index": 0, "id": "fixture-call-1", "type": "function",
                "function": {"name": "docs_search_docs", "arguments": '{"query":"приоритет","limit":1}'},
            }]}
            finish = "tool_calls"
        def chunk(choice):
            return {"id": "fixture-1", "object": "chat.completion.chunk", "created": 0,
                    "model": "lab-fixture", "choices": [choice]}
        payload = "".join("data: "+json.dumps(x, ensure_ascii=False)+"\n\n" for x in [
            chunk({"index":0,"delta":delta,"finish_reason":None}),
            chunk({"index":0,"delta":{},"finish_reason":finish}),
        ]) + "data: [DONE]\n\n"
        body = payload.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opencode", default="opencode", help="Путь к исполняемому файлу OpenCode 1.x")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent.parent
    run(args.opencode, base)


def run(executable, base):
    with TemporaryDirectory() as directory, ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        config_path = Path(directory) / "opencode.json"
        config_path.write_text(json.dumps({
            "enabled_providers": ["lab-local"],
            "provider": {"lab-local": {"npm": "@ai-sdk/openai-compatible", "name": "Lab fixture",
                                      "options": {"baseURL": f"http://127.0.0.1:{server.server_port}/v1",
                                                  "apiKey": "fixture-only"},
                                      "models": {"lab-fixture": {"name": "Lab fixture"}}}},
            "mcp": {"docs": {"type": "local", "enabled": True, "command": [
                sys.executable, str(base / "agent" / "docs_server.py")]}},
            "permission": {"*": "deny", "docs_search_docs": "allow", "docs_read_doc": "allow",
                           "docs_add_note": "ask"},
        }), encoding="utf-8")
        process = subprocess.run([
            executable, "run", "--pure", "--format", "json",
            "-m", "lab-local/lab-fixture", "Какой приоритет по умолчанию? Используй docs_search_docs.",
        ], env=dict(os.environ, OPENCODE_CONFIG=str(config_path),
                    OPENCODE_DISABLE_MODELS_FETCH="true", OPENCODE_DISABLE_AUTOUPDATE="true"),
           cwd=base, capture_output=True, encoding="utf-8", timeout=30)
        print(process.stdout, end="")
        if process.returncode or "Средний приоритет: mid [tasks.md]." not in process.stdout:
            print(process.stderr)
            raise SystemExit(process.returncode or 1)
        server.shutdown()


if __name__ == "__main__":
    main()
