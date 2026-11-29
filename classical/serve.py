"""HTTP /act server (program form) around ClassicalPolicy, for the harness and the judged image.

  PYTHONPATH=<engine>:<repo>/sim:<repo>/classical python classical/serve.py   # listens on $RC_POLICY_PORT (8080)
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent, HERE.parent / "sim", HERE.parent / "sim" / "datagen"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.pop("RC_CLASSICAL_PRIVILEGED_EVAL", None)   # the server never reads privileged state
STATE = {"policy": None, "error": None}
LOCK = threading.Lock()


def warmup():
    """Load everything an episode needs before /readyz says ready: the segmenter weights, the engine, the expert,
    and one twin model compile, so the first episode's /act budget pays for none of it."""
    import numpy as np
    t0 = time.time()
    from classical.perception import estimator
    from classical.perception.segnet import Segmenter
    if estimator._DEFAULT is None:
        estimator._DEFAULT = estimator.SceneEstimator()
    if getattr(estimator._DEFAULT, "segmenter", None) is None:
        estimator._DEFAULT.segmenter = Segmenter()
    blank = np.zeros((360, 640, 3), np.uint8)
    estimator._DEFAULT.segmenter([blank, blank, blank])
    import scripted  # noqa: F401
    from governor import Governor  # noqa: F401
    from classical.spec import GoalSpec, PartEstimate, PartRef, SceneEstimate, TaskSpec
    from twin import from_estimate
    from scripted import make_expert
    sc = SceneEstimate(fixture_xy=np.array([0.66 + 0.10, 0.15 - 0.10]), fixture_yaw=0.0, parts=[
        PartEstimate(part="bolt_m30x100", pos=np.array([0.72, -0.22, 0.02]), quat=np.array([1.0, 0, 0, 0]))])
    try:
        from rc_engine.tasks.fixture import NOMINAL_POSE
        sc.fixture_xy, sc.fixture_yaw = np.array([NOMINAL_POSE.x, NOMINAL_POSE.y]), float(NOMINAL_POSE.yaw)
    except Exception:
        pass
    spec = TaskSpec(parts=[PartRef(id="bolt_m30x100", part="bolt_m30x100", instance=0)],
                    goals=[GoalSpec(part="bolt_m30x100", seat="tray")])
    tw = from_estimate(spec, sc)
    ex = make_expert(tw.sim)
    for _ in range(3):
        dq, g = ex.act(tw.sim)
        tw.step(dq, g)
    print(f"[classical] warmup {time.time() - t0:.1f} s", flush=True)


def load():
    try:
        from policy import ClassicalPolicy
        pol = ClassicalPolicy(chunk=int(os.environ.get("RC_CHUNK", "16")))
        warmup()
        STATE["policy"] = pol
        print("[classical] ready", flush=True)
    except Exception:
        traceback.print_exc()
        STATE["error"] = "policy failed to load"


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def log_message(self, fmt, *args):
        pass

    def send_json(self, status, body, headers=None):
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/healthz":
            self.send_json(200, {})
        elif self.path == "/readyz":
            body = {"ready": STATE["policy"] is not None, "contract": "v0", "schema_version": 3}
            if STATE["error"]:
                body["error"] = STATE["error"]
            self.send_json(200, body)
        else:
            self.send_json(404, {"error": "no route"})

    def do_POST(self):
        if self.path != "/act":
            return self.send_json(404, {"error": "no route"})
        if STATE["policy"] is None:
            return self.send_json(503, {"error": "not ready"})
        try:
            env = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))) or b"{}")
        except ValueError as exc:
            return self.send_json(400, {"error": f"invalid JSON: {exc}"})
        ep, step = env.get("episode_id"), env.get("step")
        t0 = time.perf_counter()
        headers = {"X-RC-Episode-Id": str(ep), "X-RC-Step": str(step)}
        try:
            with LOCK:
                action = STATE["policy"].act(env)
        except Exception as exc:
            traceback.print_exc()
            action = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
            STATE["act_errors"] = STATE.get("act_errors", 0) + 1
            # visible to an evaluator reading the reply headers (the body keeps the contract's fields only)
            msg = f"{type(exc).__name__}: {exc}"[:200].replace("\n", " ").replace("\r", " ")
            headers["X-RC-Act-Error"] = msg.encode("ascii", "replace").decode("ascii")
            headers["X-RC-Act-Errors"] = str(STATE["act_errors"])
            print(f"[classical] act failed at {ep}/{step}: {type(exc).__name__}: {exc}", flush=True)
        if os.environ.get("RC_CLASSICAL_LOG"):
            print(f"[classical] {ep} {step} {1000 * (time.perf_counter() - t0):.0f} ms", flush=True)
        self.send_json(200, {"episode_id": ep, "step": step, "action": action}, headers)


def main():
    port = int(os.environ.get("RC_POLICY_PORT") or 8080)
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=load, daemon=True).start()
    print(f"[classical] listening on {port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
