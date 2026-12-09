# e2e-llm

**Your own private LLM API on a cloud GPU in one command. It shuts itself down when you stop using it.**

`e2e-llm` rents a GPU on [NVIDIA Brev](https://brev.nvidia.com/) or
[E2E Networks](https://www.e2enetworks.com/), serves any Hugging Face model with
[vLLM](https://github.com/vllm-project/vllm), and gives you an
OpenAI-compatible endpoint plus an API key. When nobody has sent a request for
30 minutes, the machine is stopped or deleted, so you never pay for an idle GPU.

```text
$ e2e-llm up --cloud brev --gpu L40S --model Qwen/Qwen2.5-14B-Instruct
[10:02:11] Creating Brev instance e2e-llm-llm-3fa2 (L40S)...
[10:06:40] Phase: installing-vllm
[10:14:03] Phase: loading-model
[10:16:22] Phase: ready

Endpoint ready.
  OPENAI_BASE_URL=http://localhost:8000/v1
  OPENAI_API_KEY=sk-e2e-...
  model: Qwen2.5-14B-Instruct
```

Any OpenAI SDK, LangChain, LlamaIndex or `curl` works unchanged.

> **Status: early.** The tests run against a fake cloud API and a fake `brev`
> CLI. The tool has not yet been run end to end on a real account. Please open
> an issue if something breaks.

## Why

- **Privacy.** Prompts and outputs stay on a machine you control, not a third-party API.
- **Data residency.** E2E Networks runs its data centres in India.
- **Cost.** You pay hourly GPU rates only while the model is in use.
- **No lock-in.** It's the same OpenAI API, so switching back is a one-line change.

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/pratik-mahalle/e2e-llm.git
cd e2e-llm
pip install .
```

## Quick start: NVIDIA Brev

1. Install the [Brev CLI](https://docs.nvidia.com/brev/cli/) and log in:

   ```bash
   brev login
   ```

2. Start a model:

   ```bash
   e2e-llm up --cloud brev --gpu L40S --model Qwen/Qwen2.5-14B-Instruct
   ```

3. Connect:

   ```bash
   e2e-llm connect
   ```

`connect` opens an SSH tunnel to `http://localhost:8000/v1` and keeps it open.
After 30 idle minutes it **stops** the instance. A stopped instance is billed
only for storage (about $0.03/hr) and keeps the downloaded model, so running
`e2e-llm connect` again restarts it in a few minutes.

## Quick start: E2E Networks

1. In [MyAccount](https://myaccount.e2enetworks.com/), open **API** in the side menu and create a token. Then export it:

   ```bash
   export E2E_API_KEY=...
   export E2E_AUTH_TOKEN=...
   export E2E_PROJECT_ID=...
   export E2E_LOCATION=Delhi
   ```

2. Pick a GPU plan:

   ```bash
   e2e-llm plans --filter L4
   ```

3. Start a model and watch it:

   ```bash
   e2e-llm up --plan <PLAN> --model Qwen/Qwen2.5-7B-Instruct --watch
   ```

You get a public HTTPS endpoint such as `https://164-52-1-2.sslip.io/v1`, with a
free Let's Encrypt certificate and no domain needed. E2E keeps billing
powered-off nodes, so an idle node is **deleted** instead of stopped.

E2E requires an SSH public key; `e2e-llm` uses `~/.ssh/id_ed25519.pub` by default.

## Use it

```bash
eval "$(e2e-llm env)"
```

```python
from openai import OpenAI

client = OpenAI()  # reads OPENAI_BASE_URL and OPENAI_API_KEY
reply = client.chat.completions.create(
    model="Qwen2.5-14B-Instruct",
    messages=[{"role": "user", "content": "Explain RAID 10 in two sentences."}],
)
print(reply.choices[0].message.content)
```

## Commands

| Command | What it does |
|---|---|
| `e2e-llm plans` | List GPU plans or instance types, cheapest first |
| `e2e-llm up` | Create a GPU machine and wait until the model answers |
| `e2e-llm connect [name]` | Brev: start the instance if stopped, open the tunnel, stop it when idle |
| `e2e-llm watch [name]` | Shut the machine down once it is idle |
| `e2e-llm status [name]` | Machine state, setup phase and idle time |
| `e2e-llm env [name]` | Print `OPENAI_BASE_URL` and `OPENAI_API_KEY` exports |
| `e2e-llm stop [name]` | Brev: stop now, keeping the disk |
| `e2e-llm down [name]` | Delete the machine permanently |
| `e2e-llm ls` | List your deployments |

`name` defaults to `llm`. Use `up --name <name>` to run several models side by side.

### Useful `up` options

| Option | Default | Meaning |
|---|---|---|
| `--cloud brev\|e2e` | `e2e`, or `$E2E_LLM_CLOUD` | Which provider to use |
| `--model` | `Qwen/Qwen2.5-7B-Instruct` | Any Hugging Face model vLLM supports |
| `--idle` | `30` | Idle minutes before shutdown (`0` = never) |
| `--hf-token` | `$HF_TOKEN` | Token for gated models such as Llama |
| `--vllm-args` | `--max-model-len 8192 --gpu-memory-utilization 0.90` | Extra `vllm serve` flags |
| `--gpu` / `--type` | `L40S` | Brev GPU name, or an exact instance type |
| `--plan` | (required) | E2E plan SKU |
| `--self-destruct` | off | E2E: the node deletes itself (see [Security](#security)) |

### Which model fits?

| GPU memory | Example models |
|---|---|
| 24 GB (L4, A10) | 7-8B, e.g. `Qwen/Qwen2.5-7B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct` |
| 48 GB (L40S, A40) | 14B, or ~32B quantised, e.g. `Qwen/Qwen2.5-32B-Instruct-AWQ` |
| 80 GB (A100, H100) | ~32B at full precision |
| 2 × 80 GB | 70B, with `--vllm-args "--tensor-parallel-size 2 --max-model-len 8192"` |

## How it works

```text
your app ──HTTPS / SSH tunnel──▶ Caddy ──▶ vLLM (127.0.0.1:8000) ──▶ GPU
                                   │
                                   └── /_e2e_llm/status ◀── watchdog (idle timer)
```

1. `up` creates the machine and passes it a first-boot script.
2. The script installs **Caddy** as the front door, the **NVIDIA driver** if the
   image lacks one, and **vLLM** in its own virtualenv. It then starts everything
   as systemd services.
3. vLLM listens only on localhost and requires the generated API key. Caddy
   exposes `/v1/*`, `/health` and a status page, and nothing else.
4. A **watchdog** reads vLLM's request counters every 30 seconds and publishes
   idle time. `watch`/`connect` reads it and stops or deletes the machine once
   the limit is reached.

The idle timer starts at boot, so a machine whose setup fails is still cleaned up.

## Security

- **Endpoint key:** each deployment gets a random API key. It is saved locally
  in `~/.e2e-llm/deployments.json`, readable only by you.
- **Brev:** nothing is exposed publicly. Traffic goes over Brev's SSH tunnel.
- **E2E:** the endpoint is public over HTTPS and protected by the API key.
  The node's security group must allow inbound ports 80 and 443.
- **Start script:** the endpoint key and `HF_TOKEN` are part of the start
  script, which your cloud console stores and can display.
- **`--self-destruct` (E2E):** this copies your E2E API token onto the node
  (in a file only root can read) so the node can delete itself. Use a
  dedicated token you can revoke. Without this flag, your cloud credentials
  never leave your machine.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Stuck before `ready` | First boot takes 10-25 min. Check the log: `brev shell <instance>` or `ssh root@<ip>`, then `sudo tail -f /var/log/e2e-llm-install.log` |
| `failed: no NVIDIA driver` | Pick a GPU image or plan that ships with drivers |
| vLLM runs out of memory | Use a smaller or quantised model, or lower `--max-model-len` |
| Brev restart fails | No capacity for that GPU right now. Wait, or `down` and `up` again |
| E2E endpoint times out | Open ports 80 and 443 in the node's security group |
| Let's Encrypt certificate fails | Use `--no-tls` (plain HTTP) as a fallback |

Ctrl-C while `up` is waiting does **not** delete the machine. Use `e2e-llm down`.

## Development

```bash
pip install -e . pytest
python -m pytest -q
```

The tests run the real start script in a sandbox (checking that secrets survive
shell quoting), run the watchdog loop, and test `up`, `watch`, `connect` and
`down` against a fake E2E API and a fake `brev` CLI.

```text
e2e_llm/
  cli.py          commands
  api.py          E2E Networks MyAccount API client
  brev.py         NVIDIA Brev CLI wrapper
  bootstrap.py    builds the first-boot script
  node/
    install.sh    runs on the GPU machine: Caddy, driver, vLLM
    watchdog.py   runs on the GPU machine: idle tracking
```
