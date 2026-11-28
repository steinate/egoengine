"""Record each provider call; only the reference condition gains one image-only user message."""
import argparse
import base64
import gzip
import hashlib
import hmac
import json
import re
import threading
import subprocess
import sys
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

def reference_parts(demo):
    manifest = json.loads((demo / "manifest.json").read_bytes())
    parts = []
    for entry in manifest["frames"]:
        data = (demo / entry["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise ValueError("Reference frame hash mismatch")
        parts.append({"type":"input_image","image_url":"data:image/jpeg;base64," +
                      base64.b64encode(data).decode("ascii")})
    return parts

def with_reference(body, parts):
    index = next(i for i,v in enumerate(body["input"]) if v.get("role") == "user")
    return {**body, "input": body["input"][:index] + [{"role":"user","content":parts}] + body["input"][index:]}

def serve(root, demo, port, upstream, native):
    parts = reference_parts(demo)
    token = (root / "relay.key").read_text().strip()
    lock = threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, data):
            self.send_response(code)
            self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            match = re.fullmatch(r"/(capture|trial)([0-9]{3})_(no_demo|human_ego)/responses", self.path)
            if not match or not hmac.compare_digest(self.headers.get("Authorization",""), "Bearer "+token):
                return self.reply(403,b'{}')
            mode, number, arm = match.groups()
            folder = root / (mode+number+"_"+arm) / "calls"
            with lock:
                folder.mkdir(parents=True, exist_ok=True)
                call = folder / ("%03d" % (len(list(folder.iterdir()))+1))
                call.mkdir()
            data = self.rfile.read(int(self.headers["Content-Length"]))
            body = json.loads(data)
            if body.get("model") != "gpt-6-astra":
                return self.reply(400,b'{"error":{"message":"wrong model"}}')
            (call/"official.json.gz").write_bytes(gzip.compress(data))
            wire = json.dumps(with_reference(body,parts),separators=(",",":")).encode() if arm=="human_ego" else data
            (call/"sent.sha256").write_text(hashlib.sha256(wire).hexdigest())
            if mode=="capture":
                return self.reply(422,b'{"error":{"message":"Unscored transport capture, no inference"}}')
            if native:
                fd = call/"wire.json"
                fd.write_bytes(wire)
                script = Path(__file__).with_name("codex_transport.py")
                try:
                    with (call/"adapter.log").open("w") as log:
                        done = subprocess.run([sys.executable,str(script),str(fd),str(call)],
                                              capture_output=True,timeout=83)
                        log.write(done.stderr.decode(errors="replace"))
                    if done.returncode:
                        raise RuntimeError("Codex adapter error")
                    response=json.loads(done.stdout)
                    (call/"response.json.gz").write_bytes(gzip.compress(done.stdout))
                    (call/"usage.json").write_text(json.dumps(response["usage"],indent=2))
                    (call/"status").write_text("200")
                    return self.reply(200,done.stdout)
                except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as err:
                    (call/"transport-error.txt").write_text(str(err))
                    return self.reply(400,b'{"error":{"message":"Codex transport interrupted"}}')
                finally:
                    fd.unlink(missing_ok=True)
            if not upstream:
                return self.reply(403,b'{"error":{"message":"No inference provider configured"}}')
            headers = {"Content-Type":"application/json"}
            for key in ("x-client-request-id","session_id","x-session-id","x-stainless-retry-count"):
                if key in self.headers:
                    headers[key]=self.headers[key]
            req = urllib.request.Request(upstream,wire,headers)
            try:
                with urllib.request.urlopen(req,timeout=87) as res:
                    code,response=res.status,res.read()
            except urllib.error.HTTPError as err:
                code,response=err.code,err.read()
            except OSError as err:
                code,response=502,json.dumps({"error":{"message":type(err).__name__}}).encode()
            (call/"response.json.gz").write_bytes(gzip.compress(response))
            (call/"status").write_text(str(code))
            if code==200:
                reply=json.loads(response)
                (call/"usage.json").write_text(json.dumps(reply.get("usage"),indent=2))
            self.reply(code,response)
    ThreadingHTTPServer(("127.0.0.1",port),Handler).serve_forever()

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("demo",type=Path)
    parser.add_argument("--port",type=int,default=19741)
    parser.add_argument("--proxy-port",type=int)
    parser.add_argument("--native",action="store_true")
    args=parser.parse_args()
    target=f"http://127.0.0.1:{args.proxy_port}/v1/responses" if args.proxy_port else None
    serve(args.root,args.demo,args.port,target,args.native)
