"""Builds the first-boot start script that turns a bare GPU node into an
OpenAI-compatible endpoint. E2E runs it once, as root, via cloud-init."""
import shlex
from importlib import resources

UNITS = {
    "e2e-llm-install.service": """[Unit]
Description=e2e-llm installer (re-runs after driver reboot until done)
After=network-online.target
Wants=network-online.target
ConditionPathExists=!/var/lib/e2e-llm/installed

[Service]
Type=oneshot
ExecStart=/opt/e2e-llm/install.sh
TimeoutStartSec=0

[Install]
WantedBy=multi-user.target
""",
    "e2e-llm-vllm.service": """[Unit]
Description=vLLM OpenAI-compatible server
After=network-online.target

[Service]
Environment=HF_HOME=/opt/hf
ExecStart=/bin/bash -c 'set -a; source /etc/e2e-llm/env; set +a; exec /opt/vllm/bin/vllm serve "$MODEL" --host 127.0.0.1 --port 8000 --api-key "$API_KEY" --served-model-name "$SERVED_NAME" $EXTRA_ARGS'
Restart=on-failure
RestartSec=10

[Install]
WantedBy=multi-user.target
""",
    "e2e-llm-watchdog.service": """[Unit]
Description=e2e-llm idle watchdog

[Service]
ExecStart=/usr/bin/python3 /opt/e2e-llm/watchdog.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
""",
    "caddy.service": """[Unit]
Description=Caddy reverse proxy (TLS for the endpoint)
After=network-online.target

[Service]
Environment=XDG_DATA_HOME=/var/lib/caddy XDG_CONFIG_HOME=/etc/caddy
ExecStart=/usr/local/bin/caddy run --config /etc/caddy/Caddyfile --adapter caddyfile
Restart=on-failure
AmbientCapabilities=CAP_NET_BIND_SERVICE

[Install]
WantedBy=multi-user.target
""",
}


def _node_file(name: str) -> str:
    return resources.files("e2e_llm.node").joinpath(name).read_text()


def _heredoc(path: str, body: str, mode: str) -> str:
    marker = "E2E_LLM_EOF"
    assert marker not in body
    return f"cat > {path} <<'{marker}'\n{body.rstrip(chr(10))}\n{marker}\nchmod {mode} {path}\n"


def render_env(values: dict) -> str:
    return "".join(f"{k}={shlex.quote(str(v))}\n" for k, v in values.items())


def render_start_script(
    *,
    node_name: str,
    model: str,
    served_name: str,
    api_key: str,
    idle_minutes: int,
    tls: bool = True,
    extra_args: str = "",
    hf_token: str = "",
    vllm_version: str = "",
    self_destruct_creds: dict | None = None,
) -> str:
    env = {
        "NODE_NAME": node_name,
        "MODEL": model,
        "SERVED_NAME": served_name,
        "API_KEY": api_key,
        "IDLE_MINUTES": idle_minutes,
        "TLS": "1" if tls else "0",
        "EXTRA_ARGS": extra_args,
        "VLLM_VERSION": vllm_version,
        "SELF_DESTRUCT": "1" if self_destruct_creds else "0",
    }
    if hf_token:
        env["HF_TOKEN"] = hf_token
    if self_destruct_creds:
        env.update(self_destruct_creds)

    parts = [
        "#!/bin/bash\nset -euo pipefail\n",
        "mkdir -p /etc/e2e-llm /opt/e2e-llm /var/lib/e2e-llm /srv/e2e-llm-status\n",
        "umask 077\n",
        _heredoc("/etc/e2e-llm/env", render_env(env), "600"),
        "umask 022\n",
        _heredoc("/opt/e2e-llm/install.sh", _node_file("install.sh"), "755"),
        _heredoc("/opt/e2e-llm/watchdog.py", _node_file("watchdog.py"), "755"),
    ]
    for unit, body in UNITS.items():
        parts.append(_heredoc(f"/etc/systemd/system/{unit}", body, "644"))
    parts.append(
        "systemctl daemon-reload\n"
        "systemctl enable e2e-llm-install.service\n"
        "systemctl start --no-block e2e-llm-install.service\n"
    )
    return "".join(parts)
