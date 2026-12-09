#!/usr/bin/env python3
"""Runs on the GPU node. Tracks the last request to vLLM and publishes
/srv/e2e-llm-status/status.json (served publicly at /_e2e_llm/status; it
holds no secrets). With SELF_DESTRUCT=1 it deletes its own node through the
E2E API once idle for IDLE_MINUTES. Standard library only."""
import json
import os
import time
import urllib.parse
import urllib.request

STATE = "/var/lib/e2e-llm"
STATUS = "/srv/e2e-llm-status/status.json"
API = "https://api.e2enetworks.com/myaccount/api/v1"
POLL = 30


def load_env(path="/etc/e2e-llm/env"):
    env = {}
    import shlex
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                parts = shlex.split(v)
                env[k] = parts[0] if parts else ""
    return env


def http(url, method="GET", headers=None, timeout=5):
    req = urllib.request.Request(url, method=method, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode()


def activity_counter():
    """Return (finished_requests, in_flight) from vLLM's Prometheus metrics,
    or None if vLLM is not up yet."""
    try:
        _, body = http("http://127.0.0.1:8000/metrics")
    except Exception:
        return None
    done = inflight = 0.0
    for line in body.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        try:
            val = float(line.rsplit(" ", 1)[1])
        except (IndexError, ValueError):
            continue
        if name == "vllm:request_success_total":
            done += val
        elif name in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
            inflight += val
    return done, inflight


def read_phase():
    try:
        with open(os.path.join(STATE, "phase")) as f:
            return f.read().strip()
    except OSError:
        return "starting"


def self_destruct(env):
    q = urllib.parse.urlencode({
        "apikey": env["E2E_API_KEY"],
        "project_id": env["E2E_PROJECT_ID"],
        "location": env.get("E2E_LOCATION", ""),
    })
    auth = {"Authorization": "Bearer " + env["E2E_AUTH_TOKEN"]}
    _, body = http(f"{API}/nodes/?{q}&page_no=1&per_page=500", headers=auth, timeout=30)
    nodes = json.loads(body).get("data") or []
    for n in nodes:
        if n.get("name") == env["NODE_NAME"]:
            http(f"{API}/nodes/{n['id']}/?{q}", method="DELETE", headers=auth, timeout=30)
            return True
    return False


def main():
    env = load_env()
    idle_limit = float(env.get("IDLE_MINUTES", "0")) * 60
    destruct = env.get("SELF_DESTRUCT") == "1"
    last_activity = time.time()  # idle clock starts at boot, so a broken node still dies
    last_done = None
    deleting = False
    os.makedirs(os.path.dirname(STATUS), exist_ok=True)

    while True:
        now = time.time()
        c = activity_counter()
        phase = read_phase()
        if c is not None:
            done, inflight = c
            phase = "ready"
            if last_done is None:
                last_done = done
                last_activity = now  # count idle from when the model is ready
            if done != last_done or inflight > 0:
                last_done = done
                last_activity = now

        idle = now - last_activity
        status = {
            "phase": phase,
            "model": env.get("SERVED_NAME"),
            "last_activity": int(last_activity),
            "idle_seconds": int(idle),
            "idle_limit_seconds": int(idle_limit),
            "self_destruct": destruct,
            "updated": int(now),
        }
        if idle_limit and idle >= idle_limit and destruct and not deleting:
            status["phase"] = "self-destructing"
            try:
                deleting = self_destruct(env)
            except Exception as e:  # keep running; retry next poll
                status["error"] = f"self-destruct failed: {e}"
        tmp = STATUS + ".tmp"
        with open(tmp, "w") as f:
            json.dump(status, f)
        os.replace(tmp, STATUS)
        time.sleep(POLL)


if __name__ == "__main__":
    main()
