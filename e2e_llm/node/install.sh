#!/bin/bash
# Runs on the GPU node (as root) via e2e-llm-install.service.
# Idempotent: safe to re-run after the driver-install reboot.
set -euo pipefail
exec >>/var/log/e2e-llm-install.log 2>&1
echo "=== install.sh start $(date -Is)"

set -a; source /etc/e2e-llm/env; set +a
STATE=/var/lib/e2e-llm
mkdir -p "$STATE" /srv/e2e-llm-status
phase() { echo "$1" > "$STATE/phase"; echo "--- phase: $1"; }

export DEBIAN_FRONTEND=noninteractive

# 1. Reverse proxy first, so the CLI can see progress while the rest installs.
phase "installing-proxy"
if ! command -v caddy >/dev/null; then
  curl -fsSL "https://caddyserver.com/api/download?os=linux&arch=amd64" -o /usr/local/bin/caddy
  chmod +x /usr/local/bin/caddy
fi
PUBLIC_IP="$(curl -fsS --max-time 10 https://api.ipify.org || hostname -I | awk '{print $1}')"
if [ "${TLS}" = "1" ]; then
  SITE="${PUBLIC_IP//./-}.sslip.io"
else
  SITE=":80"
fi
mkdir -p /etc/caddy
cat > /etc/caddy/Caddyfile <<EOF
${SITE} {
	handle /_e2e_llm/status {
		root * /srv/e2e-llm-status
		rewrite * /status.json
		file_server
	}
	handle /v1/* {
		reverse_proxy 127.0.0.1:8000 {
			flush_interval -1
		}
	}
	handle /health {
		reverse_proxy 127.0.0.1:8000
	}
	respond 404
}
EOF
systemctl daemon-reload
systemctl enable --now e2e-llm-watchdog.service caddy.service

# 2. GPU driver. GPU images usually ship one; if not, install and reboot once.
if ! nvidia-smi >/dev/null 2>&1; then
  if [ -f "$STATE/driver-attempted" ]; then
    phase "failed: no NVIDIA driver after install+reboot"
    exit 1
  fi
  phase "installing-gpu-driver"
  touch "$STATE/driver-attempted"
  apt-get update
  apt-get install -y ubuntu-drivers-common
  ubuntu-drivers install --gpgpu || ubuntu-drivers autoinstall
  phase "rebooting-for-driver"
  systemctl reboot
  exit 0
fi
nvidia-smi

# 3. vLLM in its own venv.
phase "installing-vllm"
if [ ! -x /opt/vllm/bin/vllm ]; then
  if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
  fi
  uv venv /opt/vllm --python 3.12
  VIRTUAL_ENV=/opt/vllm uv pip install "vllm${VLLM_VERSION:+==$VLLM_VERSION}"
fi

# 4. Start serving. The watchdog flips the phase to "ready" once /health answers.
phase "loading-model"
systemctl enable --now e2e-llm-vllm.service
touch "$STATE/installed"
echo "=== install.sh done $(date -Is)"
