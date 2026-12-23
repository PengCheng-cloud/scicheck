"""A small local server that plays the language model.

`replies` is a list, used in order; the last one is repeated. Each entry is
    a dict    sent as the model's JSON answer
    a number  sent as an HTTP error (401, 429, ...); 302 redirects to the address in `redirect_to`
    "broken"  an answer that is not JSON
    "slow"    one byte per 0.05 seconds, for ever
    "silent"  the headers and one byte, then nothing
    ("raw", x)  x is sent as the "content" of the answer, whatever type it has
    ("body", x) x is sent as the whole body
    ("lost", x) x is the answer, but the reported prompt length shows that the papers got lost
    "cut"     the connection ends in the middle of the answer
    a function(prompt) -> one of the above
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from scicheck.config import Settings


class FakeLLM:
    def __init__(self, port: int = 0, host: str = "127.0.0.1"):
        self.replies, self.prompts, self.keys = [{"action": "abstain", "reason": "Nothing fits."}], [], []
        fake, lock = self, threading.Lock()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                prompt = "\n".join(m["content"] for m in body["messages"])
                with lock:
                    fake.prompts.append(prompt)
                    fake.keys.append(self.headers.get("authorization"))
                    reply = fake.replies[min(len(fake.prompts), len(fake.replies)) - 1]
                if callable(reply):
                    reply = reply(prompt)
                if isinstance(reply, int):
                    self.send_response(reply)
                    if reply == 302:
                        self.send_header("location", fake.redirect_to)
                    self.send_header("content-length", "0")
                    self.end_headers()
                    return
                text = "I think it is true." if reply == "broken" else json.dumps(reply)
                usage = {"total_tokens": 10}
                if isinstance(reply, tuple) and reply[0] == "lost":
                    text, usage = json.dumps(reply[1]), {"total_tokens": 300, "prompt_tokens": 100}
                if isinstance(reply, tuple) and reply[0] == "raw":
                    text = reply[1]
                raw = json.dumps({"model": "fake-1", "choices": [{"message": {"content": text}}],
                                  "usage": usage}).encode()
                if isinstance(reply, tuple) and reply[0] == "body":
                    raw = json.dumps(reply[1]).encode()
                self.send_response(200)
                self.send_header("content-length", str(len(raw)))
                self.end_headers()
                try:
                    if reply == "slow":
                        for _ in range(600):
                            self.wfile.write(b" ")
                            self.wfile.flush()
                            time.sleep(0.05)
                    if reply == "silent":
                        self.wfile.write(b" ")
                        self.wfile.flush()
                        time.sleep(5)
                    self.wfile.write(raw[:len(raw) // 2] if reply == "cut" else raw)
                except OSError:
                    pass

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    @property
    def settings(self) -> Settings:
        return Settings(base_url=f"http://127.0.0.1:{self.port}/v1", model="fake", api_key="test-key")

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def container_reply(prompt: str):
    """For scripts/container_test.sh: one good answer, one citation of a paper that was not shown."""
    if "UNSEEN" in prompt:
        return {"grades": [{"id": "S99", "says": "supports", "why": "x"}],
                "next": {"action": "answer", "label": "SUPPORT", "ids": ["S99"]}}
    return {"grades": [{"id": "S1", "says": "supports", "why": "It says so."}],
            "next": {"action": "answer", "label": "SUPPORT", "ids": ["S1"]}}


if __name__ == "__main__":
    fake = FakeLLM(port=8099, host="0.0.0.0")
    fake.replies = [container_reply]
    print("fake model on port 8099", flush=True)
    threading.Event().wait()
