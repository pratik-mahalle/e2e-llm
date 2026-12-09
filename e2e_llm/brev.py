"""NVIDIA Brev backend: drives the `brev` CLI (https://docs.nvidia.com/brev/cli/).
Brev has no public API endpoint without browser auth, so the model is
reached through `brev port-forward` (an SSH tunnel to localhost), and an
idle instance is *stopped* (storage-only billing) rather than deleted."""
import json
import shutil
import subprocess


class BrevError(RuntimeError):
    pass


def _run(args, timeout=None, check=True):
    if not shutil.which(args[0]):
        raise BrevError("`brev` CLI not found. Install it and log in: "
                        "https://docs.nvidia.com/brev/cli/  then `brev login`.")
    p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise BrevError(f"{' '.join(args[:3])} failed: {(p.stderr or p.stdout).strip()[-500:]}")
    return p


class Brev:
    def __init__(self, run=_run):
        self.run = run

    def search(self, gpu_name=None):
        args = ["brev", "search"] + (["--gpu-name", gpu_name] if gpu_name else []) + ["--sort", "price"]
        return self.run(args).stdout

    def create(self, name, script_path, instance_type=None, gpu_name=None, min_vram=None,
               timeout=900):
        args = ["brev", "create", name, "-s", f"@{script_path}", "--timeout", str(timeout)]
        if instance_type:
            args += ["--type", instance_type]
        if gpu_name:
            args += ["--gpu-name", gpu_name]
        if min_vram:
            args += ["--min-vram", str(min_vram)]
        self.run(args, timeout=timeout + 120)

    def state(self, name):
        """RUNNING / STOPPED / ... or None if the instance is gone."""
        out = self.run(["brev", "ls", "--json"]).stdout
        try:
            data = json.loads(out)
        except ValueError:
            raise BrevError(f"unexpected `brev ls --json` output: {out[:200]}")
        if isinstance(data, dict):
            data = data.get("workspaces") or data.get("instances") or data.get("items") or []
        for inst in data:
            if inst.get("name") == name:
                s = inst.get("status") or inst.get("state") or ""
                return str(s).upper()
        return None

    def status_json(self, name):
        p = self.run(["brev", "exec", name,
                      "cat /srv/e2e-llm-status/status.json 2>/dev/null || echo '{}'"],
                     timeout=90, check=False)
        if p.returncode != 0:
            return None
        for line in reversed(p.stdout.strip().splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line) or None
                except ValueError:
                    return None
        return None

    def start(self, name):
        self.run(["brev", "start", name], timeout=1200)

    def stop(self, name):
        self.run(["brev", "stop", name], timeout=600)

    def delete(self, name):
        self.run(["brev", "delete", name], timeout=600)

    def port_forward(self, name, local_port, remote_port=80):
        """Returns a running Popen; caller terminates it."""
        if not shutil.which("brev"):
            raise BrevError("`brev` CLI not found.")
        return subprocess.Popen(["brev", "port-forward", name, "--port", f"{local_port}:{remote_port}"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)


def wrap_for_brev(script: str) -> str:
    """Brev runs startup scripts as the default user; ours needs root."""
    marker = "E2E_LLM_BREV_OUTER"
    assert marker not in script
    return (f"#!/bin/bash\nset -e\ncat > /tmp/e2e-llm-boot.sh <<'{marker}'\n{script.rstrip()}\n{marker}\n"
            "sudo bash /tmp/e2e-llm-boot.sh\n")
