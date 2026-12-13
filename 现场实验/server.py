"""Local-only experimental workspace. Launch from the stable project's root."""

import argparse
from contextlib import contextmanager
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from urllib.parse import parse_qs, urlsplit
from zipfile import BadZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from . import experiment as lab
from demo.build_process import data_summary
from traffic.runtime import machine_info
import numpy as np
import torch

WEB = lab.HOME / "web"


@contextmanager
def exclusive_store():
    """Only the owner may recover or start jobs in this experiment store."""
    lab.STORE.mkdir(parents=True, exist_ok=True)
    with (lab.STORE / ".server.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("本机已经有一个实验服务在使用同一记录目录。") from exc
        yield


@lru_cache(maxsize=3)
def profile(eid):
    ds = lab.dataset(eid)
    with np.load(lab.dataset_files(eid)[0], allow_pickle=False) as z:
        quality, splits, profiles = data_summary(ds, z["data"], ds.metadata())
    return dict(quality=quality, splits=splits, profiles=profiles)


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, body, mime, status=200, filename=None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header(
                "Content-Disposition", 'attachment; filename="' + filename + '"'
            )
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, obj, status=200):
        self.send_bytes(
            json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(),
            "application/json; charset=utf-8",
            status,
        )

    def do_GET(self):
        self.dispatch(False)

    def do_POST(self):
        self.dispatch(True)

    def dispatch(self, post):
        port = self.server.server_port
        host = self.headers.get("Host", "")
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}") or (
            post and self.headers.get("Origin") != "http://" + host
        ):
            self.send_json({"error": "请从本机实验网页发起操作"}, 403)
            return
        path = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(path.query).items()}
        try:
            if post:
                size = int(self.headers.get("Content-Length", 0))
                limit = 32 * 1024**2 if path.path == "/api/load" else 4096
                if not 0 < size <= limit:
                    raise ValueError("无效的上传大小")
                self.connection.settimeout(45)
                payload = self.rfile.read(size)
                if len(payload) != size:
                    raise ValueError("上传不完整")
                if path.path == "/api/load":
                    self.send_json(lab.create(payload), 201)
                elif path.path in ("/api/train", "/api/predict", "/api/evaluate"):
                    req = json.loads(payload)
                    self.send_json(
                        lab.launch(req["experiment"], path.path.split("/")[-1], req),
                        202,
                    )
                else:
                    self.send_error(404)
            elif path.path == "/api/system":
                self.send_json(self.server.info)
            elif path.path == "/api/experiments":
                # The archive still requires weights. Live workspaces also
                # include datasets awaiting their first training run.
                if q.get("scope") == "live":
                    items = []
                    for info in lab.experiments():
                        runs = lab.snapshot(info["id"])["runs"]
                        running = next((r for r in runs if r["status"] in lab.ACTIVE), None)
                        selected = running or (runs[-1] if runs else None)
                        items.append(dict(
                            id=info["id"], created=info["created"], count=len(runs),
                            status=selected["status"] if selected else "ready",
                        ))
                    self.send_json(items)
                    return
                current = [
                    dict(id=e["id"], created=e["created"], sha256=e["sha256"])
                    for e in lab.experiments()
                    if any(r.get("weights") for r in lab.snapshot(e["id"])["runs"])
                ]
                old = [
                    dict(
                        id="legacy-" + r["id"],
                        created=r["saved"],
                        label="旧版 · " + r["model"],
                    )
                    for r in lab.legacy_records()
                ]
                self.send_json(current + old)
            elif path.path == "/api/state":
                self.send_json(lab.snapshot(q["experiment"]))
            elif path.path == "/api/profile":
                self.send_json(profile(q["experiment"]))
            elif path.path in ("/api/window", "/api/forecast"):
                args = [int(q[k]) for k in ("station", "origin", "gap")]
                self.send_json(
                    lab.window(q["experiment"], *args)
                    if path.path == "/api/window"
                    else lab.forecast_one(q["experiment"], q["run"], *args)
                )
            elif path.path == "/api/artifact":
                if q["experiment"].startswith("legacy-"):
                    archive = lab.legacy_snapshot(q["experiment"])["runs"][0]
                    if (
                        q["run"] != archive["id"]
                        or q["file"] not in archive["artifacts"]
                    ):
                        raise ValueError("旧实验文件不存在")
                    path = lab.ROOT / "runs/web" / archive["id"] / q["file"]
                    self.send_bytes(
                        path.read_bytes(),
                        "application/octet-stream",
                        filename=path.name,
                    )
                    return
                folder = lab.run_dir(q["experiment"], q["run"])
                state = lab.read(folder / "run.json")
                allowed = {"run.json"}
                if state.get("weights"):
                    allowed.update([state["weights"], "history.csv", "batch_loss.csv"])
                if state.get("predictions"):
                    allowed.add(state["predictions"])
                if state["status"] == "evaluated":
                    allowed.add("metrics.csv")
                file = q["file"]
                if file not in allowed:
                    raise ValueError("产物尚不可用")
                self.send_bytes(
                    (folder / file).read_bytes(),
                    "application/octet-stream",
                    filename=file,
                )
            else:
                assets = {
                    "/": WEB / "index.html",
                    "/app.js": WEB / "app.js",
                    "/training-monitor.js": WEB / "training-monitor.js",
                    "/training-monitor.css": WEB / "training-monitor.css",
                    "/style.css": WEB / "style.css",
                    "/theme.css": lab.ROOT
                    / "demo/evaluation-preview/design-system.css",
                    "/brand.svg": lab.ROOT / "demo/icons/yuliu.svg",
                }
                file = assets.get(path.path)
                if file:
                    self.send_bytes(
                        file.read_bytes(),
                        mimetypes.guess_type(file)[0] or "application/octet-stream",
                    )
                else:
                    self.send_error(404)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except (KeyError, ValueError, TypeError, BadZipFile, FileNotFoundError) as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception as exc:
            import traceback

            traceback.print_exc()
            self.send_json({"error": str(exc)}, 500)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with (
        exclusive_store(),
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server,
    ):
        lab.recover()
        info = machine_info()
        info.pop("device", None)
        info.update(
            service="yuliu-live-v2",
            cuda_available=torch.cuda.is_available(),
            cuda_runtime=torch.version.cuda,
            devices=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
        )
        server.info = info
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if args.open:
            import webbrowser

            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
