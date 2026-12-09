# e2e-llm

One command to a private, OpenAI-compatible LLM endpoint on a GPU cloud:
[E2E Networks](https://www.e2enetworks.com/) (India) or
[NVIDIA Brev](https://brev.nvidia.com/). The machine shuts down when nobody has
used it for a while, so you stop paying for idle GPUs.

## Quick start on NVIDIA Brev (L40S, 48 GB, ~$1.77/hr)

```bash
pip install .
brev login                      # Brev CLI: https://docs.nvidia.com/brev/cli/
e2e-llm up --cloud brev --gpu L40S --model Qwen/Qwen2.5-14B-Instruct
e2e-llm connect                 # tunnel -> http://localhost:8000/v1, stops the instance when idle
```

- **Private by default.** Nothing is exposed publicly; `connect` opens a
  `brev port-forward` SSH tunnel to `localhost:8000`. (Brev's public tunnels need a
  browser login, so they don't work for API clients.)
- **Idle = stop, not delete.** A stopped Brev instance bills only storage
  (~$0.03/hr) and keeps the downloaded model, so the next `connect` restarts it
  and is serving again in a few minutes. `e2e-llm down` deletes it for good.
- If Brev has no capacity for that GPU when you restart, the start fails and
  you wait or `down` and `up` again (Brev's stop/start caveat).
- 48 GB fits: 7-14B models in bf16, ~32B with AWQ/GPTQ quantised weights
  (e.g. `Qwen/Qwen2.5-32B-Instruct-AWQ`).
- `--type l40s-48gb.1x` picks an exact instance type; `e2e-llm plans --cloud brev --filter L40S` lists them.
- `export E2E_LLM_CLOUD=brev` to make Brev the default.

## E2E Networks

```
e2e-llm up --plan <GPU plan> --model Qwen/Qwen2.5-7B-Instruct
...
Endpoint ready.
  OPENAI_BASE_URL=https://164-52-1-2.sslip.io/v1
  OPENAI_API_KEY=sk-e2e-...
```

Any OpenAI client works unchanged: point `base_url` and `api_key` at it.

## How it works

1. `up` calls the MyAccount API (`POST /nodes/`) to create a GPU node, passing
   a first-boot **start script**.
2. On the node, the script installs:
   - **Caddy** with an automatic Let's Encrypt cert for `<ip>.sslip.io` (HTTPS, no domain needed)
   - the NVIDIA driver, only if the image lacks one (one reboot)
   - **vLLM** serving your Hugging Face model on `127.0.0.1:8000`, protected by a random API key
   - a **watchdog** that reads vLLM's request counters and publishes idle time at `/_e2e_llm/status`
3. Only `/v1/*`, `/health` and the status page are exposed.
4. When idle for `--idle` minutes (default 30) the node is **deleted**, not powered off,
   because powered-off E2E nodes are still billed. Two ways:
   - `e2e-llm watch` (or `up --watch`) on your machine deletes it. Your E2E token never leaves your laptop.
   - `up --self-destruct`: the node deletes itself. Needs your E2E token on the node
     (root-only file). Use a dedicated token you can revoke.

## Setup

```bash
pip install .
export E2E_API_KEY=...  E2E_AUTH_TOKEN=...  E2E_PROJECT_ID=...   # MyAccount → API → Create token
export E2E_LOCATION=Delhi        # optional
export HF_TOKEN=hf_...           # only for gated models (Llama etc.)
```

You also need an SSH public key (`~/.ssh/id_ed25519.pub`); E2E requires one.

## Commands

| Command | What it does |
|---|---|
| `e2e-llm plans [--filter L4]` | GPU plans in your region, cheapest first |
| `e2e-llm up --plan P [--model M] [--idle 30] [--watch \| --self-destruct]` | create + wait until the model answers |
| `e2e-llm status [name]` | node state, setup phase, idle time, price |
| `e2e-llm watch [name]` | delete the node once idle |
| `e2e-llm env [name]` | print `OPENAI_BASE_URL` / `OPENAI_API_KEY` exports |
| `e2e-llm connect [name]` | Brev: start if stopped, tunnel to localhost, stop when idle |
| `e2e-llm stop [name]` | Brev: stop now, keep disk |
| `e2e-llm down [name]` | delete now |
| `e2e-llm ls` | local deployments (`~/.e2e-llm/deployments.json`, mode 600) |

Pick a model that fits the GPU: 7-8B models in fp16 fit a 24 GB L4/A10; 70B
needs 2×H100 (add `--vllm-args "--tensor-parallel-size 2 --max-model-len 8192"`).

## Things to know

- **First boot takes 10-25 min** (driver check, vLLM install, model download).
  Billing runs from node creation. Ctrl-C while waiting does not delete the node.
- The idle clock starts at boot, so a node whose setup fails still gets cleaned up.
- The endpoint API key and `HF_TOKEN` are part of the start script, which E2E
  stores and shows in your console.
- The node's security group must allow inbound 80 and 443 (`--security-group ID`
  to choose one). Debug with `ssh root@<ip> tail -f /var/log/e2e-llm-install.log`.
- `sslip.io` certs come from Let's Encrypt; if issuance fails, use `--no-tls` (plain HTTP).

## Tests

```bash
python -m pytest -q
```

The tests run the real start script in a sandbox (checking that tricky secrets
survive shell quoting and the vLLM command line), run the watchdog loop, and
drive `up` / `watch` / `connect` / `down` against a fake E2E API and a fake
`brev` CLI. They have **not** run against the real E2E API or Brev yet.
