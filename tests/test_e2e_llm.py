import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from e2e_llm import api, bootstrap, cli
from e2e_llm.node import watchdog

TRICKY = {
    "node_name": "e2e-llm-llm-ab12",
    "model": "meta-llama/Llama-3.1-8B-Instruct",
    "served_name": "llama 8b's",          # space + quote
    "api_key": "sk-e2e-a$b`c\"d",          # shell metachars
    "idle_minutes": 30,
    "extra_args": "--max-model-len 8192 --gpu-memory-utilization 0.90",
    "hf_token": "hf_x'y",
}


def run_script_in_sandbox(script, tmp_path):
    """Execute the start script with absolute paths redirected into tmp_path
    and systemctl stubbed out."""
    root = tmp_path / "root"
    for d in ("etc/systemd/system", "opt", "var/lib", "srv"):
        (root / d).mkdir(parents=True, exist_ok=True)
    for prefix in ("/etc/", "/opt/", "/var/lib/", "/srv/"):
        script = script.replace(" " + prefix, " " + str(root) + prefix)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    (bindir / "systemctl").write_text("#!/bin/sh\necho systemctl \"$@\" >> \"$SYSTEMCTL_LOG\"\n")
    (bindir / "systemctl").chmod(0o755)
    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}",
               SYSTEMCTL_LOG=str(tmp_path / "systemctl.log"))
    subprocess.run(["bash", "-c", script], check=True, env=env)
    return root, (tmp_path / "systemctl.log").read_text()


def test_start_script_writes_files_and_env_round_trips(tmp_path):
    script = bootstrap.render_start_script(**TRICKY)
    assert len(script) < 60_000
    root, calls = run_script_in_sandbox(script, tmp_path)

    envf = root / "etc/e2e-llm/env"
    assert oct(envf.stat().st_mode)[-3:] == "600"
    # Bash sees exact values...
    out = subprocess.run(
        ["bash", "-c", f'set -a; source {envf}; printf "%s\\n" "$SERVED_NAME" "$API_KEY" "$HF_TOKEN" "$EXTRA_ARGS"'],
        capture_output=True, text=True, check=True).stdout.splitlines()
    assert out == [TRICKY["served_name"], TRICKY["api_key"], TRICKY["hf_token"], TRICKY["extra_args"]]
    # ...and so does the watchdog's parser.
    parsed = watchdog.load_env(str(envf))
    assert parsed["API_KEY"] == TRICKY["api_key"] and parsed["SELF_DESTRUCT"] == "0"
    assert "E2E_AUTH_TOKEN" not in parsed

    for f in ("opt/e2e-llm/install.sh", "opt/e2e-llm/watchdog.py",
              "etc/systemd/system/e2e-llm-vllm.service", "etc/systemd/system/caddy.service"):
        assert (root / f).exists(), f
    src = (Path(bootstrap.__file__).parent / "node/install.sh").read_text()
    assert len((root / "opt/e2e-llm/install.sh").read_text().splitlines()) == len(src.splitlines())
    subprocess.run(["bash", "-n", str(root / "opt/e2e-llm/install.sh")], check=True)
    subprocess.run([sys.executable, "-m", "py_compile", str(root / "opt/e2e-llm/watchdog.py")], check=True)
    assert "enable e2e-llm-install.service" in calls and "start --no-block" in calls


def test_self_destruct_creds_only_when_asked(tmp_path):
    creds = {"E2E_API_KEY": "k", "E2E_AUTH_TOKEN": "t", "E2E_PROJECT_ID": "1", "E2E_LOCATION": "Delhi"}
    script = bootstrap.render_start_script(**TRICKY, self_destruct_creds=creds)
    root, _ = run_script_in_sandbox(script, tmp_path)
    parsed = watchdog.load_env(str(root / "etc/e2e-llm/env"))
    assert parsed["SELF_DESTRUCT"] == "1" and parsed["E2E_AUTH_TOKEN"] == "t"


def test_vllm_unit_command_expands_correctly(tmp_path):
    """The ExecStart must pass EXTRA_ARGS as separate flags and the rest as single args."""
    unit = bootstrap.UNITS["e2e-llm-vllm.service"]
    cmd = next(l for l in unit.splitlines() if l.startswith("ExecStart=")).split("=", 1)[1]
    inner = cmd.split("-c '", 1)[1].rsplit("'", 1)[0]
    envf = tmp_path / "env"
    envf.write_text(bootstrap.render_env({"MODEL": "m/x", "API_KEY": "a b", "SERVED_NAME": "s",
                                          "EXTRA_ARGS": "--max-model-len 8192"}))
    fake = tmp_path / "vllm"
    fake.write_text('#!/bin/sh\nfor a in "$@"; do echo "[$a]"; done\n'); fake.chmod(0o755)
    inner = inner.replace("/etc/e2e-llm/env", str(envf)).replace("/opt/vllm/bin/vllm", str(fake))
    out = subprocess.run(["bash", "-c", inner], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["[serve]", "[m/x]", "[--host]", "[127.0.0.1]", "[--port]", "[8000]",
                           "[--api-key]", "[a", "b]", "[--served-model-name]", "[s]",
                           "[--max-model-len]", "[8192]"]


METRICS = """# HELP vllm:request_success_total x
# TYPE vllm:request_success_total counter
vllm:request_success_total{engine="0",finished_reason="stop",model_name="q"} 3.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="q"} 2.0
vllm:num_requests_running{engine="0",model_name="q"} 1.0
vllm:num_requests_waiting{engine="0",model_name="q"} 0.0
vllm:request_success_created{engine="0"} 1.7e9
"""


def test_watchdog_parses_vllm_metrics(monkeypatch):
    monkeypatch.setattr(watchdog, "http", lambda *a, **k: (200, METRICS))
    assert watchdog.activity_counter() == (5.0, 1.0)
    def down(*a, **k): raise OSError("refused")
    monkeypatch.setattr(watchdog, "http", down)
    assert watchdog.activity_counter() is None


# --- CLI flow against a fake E2E API ---------------------------------------
class FakeResp:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, json.dumps(body)
        self.ok = status < 400
    def json(self):
        return self._body


class FakeE2E:
    PLANS = [
        {"plan": "GDC3-L4-1-Ubuntu-22.04-Delhi", "image": "Ubuntu-22.04-GPU",
         "specs": {"ram": "50", "price_per_hour": 49.0, "gpu_card_details": {"name": "L4"}}},
        {"plan": "C3-4vCPU-8RAM", "image": "Ubuntu-22.04-Distro", "specs": {"price_per_hour": 3.1}},
    ]

    def __init__(self):
        self.calls, self.nodes, self.polls = [], {}, 0

    def request(self, method, url, params=None, json=None, headers=None, timeout=None):
        assert headers["Authorization"] == "Bearer SECRET-TOK-9f3" and params["apikey"] == "KEY"
        assert params["project_id"] == "42"
        path = url.split("/api/v1", 1)[1]
        self.calls.append((method, path, json))
        if method == "GET" and path == "/images/":
            return FakeResp(200, {"code": 200, "data": self.PLANS})
        if method == "POST" and path == "/nodes/":
            self.nodes[777] = {"id": 777, "name": json["name"], "status": "Creating",
                               "public_ip_address": "", "price": "Rs. 49/Hour"}
            return FakeResp(200, {"code": 200, "data": self.nodes[777]})
        if method == "GET" and path == "/nodes/777/":
            self.polls += 1
            if self.polls >= 2:
                self.nodes[777].update(status="Running", public_ip_address="164.52.1.2")
            return FakeResp(200, {"code": 200, "data": self.nodes[777]})
        if method == "DELETE" and path == "/nodes/777/":
            self.nodes.pop(777, None)
            return FakeResp(200, {"code": 200, "data": {}})
        return FakeResp(404, {"code": 404, "message": "not found"})


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("E2E_API_KEY", "KEY")
    monkeypatch.setenv("E2E_AUTH_TOKEN", "SECRET-TOK-9f3")
    monkeypatch.setenv("E2E_PROJECT_ID", "42")
    monkeypatch.setattr(cli, "STATE_FILE", tmp_path / "state" / "deployments.json")
    monkeypatch.setattr(cli, "POLL", 0)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    key = tmp_path / "id.pub"; key.write_text("ssh-ed25519 AAAA test")
    fake = FakeE2E()
    real_init = api.E2EClient.__init__
    monkeypatch.setattr(api.E2EClient, "__init__",
                        lambda self, *a, **k: real_init(self, *a, **{**k, "session": fake}))
    phases = iter([None, {"phase": "installing-vllm"}, {"phase": "loading-model"},
                   {"phase": "ready", "idle_seconds": 0}])
    statuses = SimpleNamespace(next=lambda dep: next(phases))
    monkeypatch.setattr(cli, "fetch_status", lambda dep: statuses.next(dep))
    return SimpleNamespace(fake=fake, key=key, statuses=statuses, tmp=tmp_path)


def test_up_status_down(env, capsys):
    cli.main(["up", "--plan", "GDC3-L4-1-Ubuntu-22.04-Delhi", "--ssh-key", str(env.key)])
    out = capsys.readouterr().out
    assert "Endpoint ready" in out
    assert "OPENAI_BASE_URL=https://164-52-1-2.sslip.io/v1" in out

    body = next(j for m, p, j in env.fake.calls if m == "POST")
    assert body["image"] == "Ubuntu-22.04-GPU"          # looked up from the plan
    assert body["default_public_ip"] is True and body["ssh_keys"] == ["ssh-ed25519 AAAA test"]
    script = body["start_scripts"][0]
    assert "SECRET-TOK-9f3" not in script                          # no creds without --self-destruct
    assert "Qwen/Qwen2.5-7B-Instruct" in script

    state = json.loads(cli.STATE_FILE.read_text())
    assert state["llm"]["ip"] == "164.52.1.2" and state["llm"]["api_key"] in script
    assert oct(cli.STATE_FILE.stat().st_mode)[-3:] == "600"

    cli.main(["env"])
    assert "export OPENAI_API_KEY=sk-e2e-" in capsys.readouterr().out

    cli.main(["down", "-y"])
    assert ("DELETE", "/nodes/777/", None) in env.fake.calls
    assert json.loads(cli.STATE_FILE.read_text()) == {}


def test_self_destruct_sends_creds(env):
    cli.main(["up", "--plan", "GDC3-L4-1-Ubuntu-22.04-Delhi", "--ssh-key", str(env.key),
              "--self-destruct"])
    body = next(j for m, p, j in env.fake.calls if m == "POST")
    assert "E2E_AUTH_TOKEN=SECRET-TOK-9f3" in body["start_scripts"][0]


def test_watch_deletes_when_idle(env, capsys):
    cli.main(["up", "--plan", "GDC3-L4-1-Ubuntu-22.04-Delhi", "--ssh-key", str(env.key), "--idle", "1"])
    seq = iter([{"phase": "ready", "idle_seconds": 20}, None, {"phase": "ready", "idle_seconds": 61}])
    env.statuses.next = lambda dep: next(seq)
    cli.main(["watch"])
    assert ("DELETE", "/nodes/777/", None) in env.fake.calls
    assert "Idle limit reached" in capsys.readouterr().out


def test_unknown_plan_and_plans_listing(env, capsys):
    with pytest.raises(SystemExit, match="not found"):
        cli.main(["up", "--plan", "NOPE", "--ssh-key", str(env.key)])
    cli.main(["plans"])
    out = capsys.readouterr().out
    assert "GDC3-L4-1" in out and "C3-4vCPU" not in out


def test_api_error_surfaces(env):
    with pytest.raises(api.E2EError, match="HTTP 404: not found"):
        api.E2EClient.from_env().get_node(999)


def test_missing_creds(monkeypatch):
    monkeypatch.delenv("E2E_AUTH_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="E2E_AUTH_TOKEN"):
        cli.main(["plans", "--cloud", "e2e"])


def test_watchdog_loop_tracks_idle_and_self_destructs(tmp_path, monkeypatch):
    envf = tmp_path / "env"
    envf.write_text(bootstrap.render_env({
        "NODE_NAME": "e2e-llm-x", "SERVED_NAME": "q", "IDLE_MINUTES": 1, "SELF_DESTRUCT": "1",
        "E2E_API_KEY": "k", "E2E_AUTH_TOKEN": "t", "E2E_PROJECT_ID": "1", "E2E_LOCATION": "Delhi"}))
    monkeypatch.setattr(watchdog, "STATUS", str(tmp_path / "srv/status.json"))
    monkeypatch.setattr(watchdog, "STATE", str(tmp_path))
    real_load = watchdog.load_env
    monkeypatch.setattr(watchdog, "load_env", lambda: real_load(str(envf)))

    clock = {"t": 1000.0}
    monkeypatch.setattr(watchdog.time, "time", lambda: clock["t"])
    counts = iter([(0, 0), (0, 1), (1, 0), (1, 0), (1, 0), (1, 0)])
    monkeypatch.setattr(watchdog, "activity_counter", lambda: next(counts))
    deleted = []

    def fake_http(url, method="GET", headers=None, timeout=5):
        assert headers == {"Authorization": "Bearer t"}
        if method == "DELETE":
            deleted.append(url); return 200, "{}"
        return 200, json.dumps({"data": [{"id": 5, "name": "other"}, {"id": 9, "name": "e2e-llm-x"}]})
    monkeypatch.setattr(watchdog, "http", fake_http)

    snapshots = []
    class Stop(Exception): pass
    def tick(_):
        snapshots.append(json.loads(Path(watchdog.STATUS).read_text()))
        if len(snapshots) == 6: raise Stop
        clock["t"] += 30
    monkeypatch.setattr(watchdog.time, "sleep", tick)
    with pytest.raises(Stop):
        watchdog.main()

    assert [s["idle_seconds"] for s in snapshots] == [0, 0, 0, 30, 60, 90]
    assert snapshots[0]["phase"] == "ready"
    assert len(deleted) == 1 and "/nodes/9/" in deleted[0]   # deleted once, the right node



# --- NVIDIA Brev ------------------------------------------------------------
from e2e_llm import brev as brev_mod


class FakeBrev:
    def __init__(self):
        self.calls, self.scripts, self.inst_state = [], [], {}
        self.statuses = iter([{"phase": "installing-vllm"}, {"phase": "ready", "idle_seconds": 0}])
        self.forwards = []

    def create(self, name, script_path, instance_type=None, gpu_name=None, min_vram=None, timeout=900):
        self.calls.append(("create", name, instance_type, gpu_name))
        self.scripts.append(Path(script_path).read_text())
        self.inst_state[name] = "RUNNING"

    def state(self, name): return self.inst_state.get(name)
    def status_json(self, name): return next(self.statuses)
    def start(self, name): self.calls.append(("start", name)); self.inst_state[name] = "RUNNING"
    def stop(self, name): self.calls.append(("stop", name)); self.inst_state[name] = "STOPPED"
    def delete(self, name): self.calls.append(("delete", name)); self.inst_state.pop(name)
    def search(self, gpu): return f"TYPE l40s-48gb.1x {gpu}"

    def port_forward(self, name, local_port, remote_port=80):
        self.forwards.append((name, local_port, remote_port))
        return SimpleNamespace(poll=lambda: None, terminate=lambda: self.calls.append(("tunnel-closed",)))


@pytest.fixture
def brev(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "STATE_FILE", tmp_path / "state" / "deployments.json")
    monkeypatch.setattr(cli, "POLL", 0)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)
    fb = FakeBrev()
    monkeypatch.setattr(cli, "brev_backend", lambda: fb)
    return fb


def test_brev_up_connect_idle_stop_restart(brev, capsys, tmp_path):
    cli.main(["up", "--cloud", "brev", "--gpu", "L40S", "--model", "Qwen/Qwen2.5-14B-Instruct"])
    out = capsys.readouterr().out
    assert "OPENAI_BASE_URL=http://localhost:8000/v1" in out and "e2e-llm connect llm" in out
    (_, inst, itype, gpu), = brev.calls
    assert inst.startswith("e2e-llm-llm-") and gpu == "L40S" and itype is None
    script = brev.scripts[0]
    assert "sudo bash /tmp/e2e-llm-boot.sh" in script and "TLS=0" in script
    assert "E2E_AUTH_TOKEN=" not in script

    # Idle while connected -> instance stopped, tunnel closed, state kept.
    brev.statuses = iter([{"phase": "ready", "idle_seconds": 1800}])
    cli.main(["connect"])
    assert ("stop", inst) in brev.calls and ("tunnel-closed",) in brev.calls
    assert brev.forwards == [(inst, 8000, 80)]
    assert json.loads(cli.STATE_FILE.read_text())["llm"]["stopped"] is True

    # Connect again -> starts it, waits ready, reopens tunnel.
    brev.statuses = iter([None, {"phase": "loading-model"}, {"phase": "ready", "idle_seconds": 0},
                          {"phase": "ready", "idle_seconds": 1800}])
    cli.main(["connect"])
    assert ("start", inst) in brev.calls and len(brev.forwards) == 2

    cli.main(["down", "-y"])
    assert ("delete", inst) in brev.calls and json.loads(cli.STATE_FILE.read_text()) == {}


def test_brev_rejects_self_destruct(brev):
    with pytest.raises(SystemExit, match="E2E-only"):
        cli.main(["up", "--cloud", "brev", "--self-destruct"])


def test_brev_wrapper_runs_inner_script_as_root(tmp_path):
    inner = "#!/bin/bash\necho \"inner ran as $(id -u)\" > " + str(tmp_path / "out") + "\n"
    wrapped = brev_mod.wrap_for_brev(inner)
    bindir = tmp_path / "bin"; bindir.mkdir()
    (bindir / "sudo").write_text('#!/bin/sh\nexec "$@"\n'); (bindir / "sudo").chmod(0o755)
    subprocess.run(["bash", "-c", wrapped], check=True,
                   env=dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}"))
    assert (tmp_path / "out").read_text().startswith("inner ran as")


def test_brev_cli_parsing():
    out = {"ls": json.dumps([{"name": "a", "status": "running"}, {"name": "b", "status": "STOPPED"}]),
           "exec": "Connecting...\nWarning: something\n{\"phase\": \"ready\", \"idle_seconds\": 12}\n"}
    seen = []
    def run(args, timeout=None, check=True):
        seen.append(args)
        return SimpleNamespace(returncode=0, stdout=out[args[1]], stderr="")
    b = brev_mod.Brev(run=run)
    assert b.state("a") == "RUNNING" and b.state("b") == "STOPPED" and b.state("zz") is None
    assert b.status_json("a") == {"phase": "ready", "idle_seconds": 12}
    assert seen[-1][:3] == ["brev", "exec", "a"]
