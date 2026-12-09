"""e2e-llm: one command to a private, OpenAI-compatible LLM endpoint on a
GPU cloud (E2E Networks or NVIDIA Brev) that shuts down when nobody uses it."""
import argparse
import json
import os
import secrets
import sys
import tempfile
import time
from pathlib import Path

import requests

from .api import E2EClient, E2EError, is_gpu_plan
from .bootstrap import render_start_script
from .brev import Brev, BrevError, wrap_for_brev

STATE_FILE = Path(os.environ.get("E2E_LLM_HOME", Path.home() / ".e2e-llm")) / "deployments.json"
NODE_TIMEOUT = 20 * 60
READY_TIMEOUT = 75 * 60
POLL = 15


def brev_backend():
    return Brev()


# --- local state ---------------------------------------------------------
def load_state():
    try:
        return json.loads(STATE_FILE.read_text())
    except FileNotFoundError:
        return {}


def save_state(state):
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.chmod(0o600)  # holds endpoint API keys
    tmp.replace(STATE_FILE)


def put_dep(name, dep):
    s = load_state(); s[name] = dep; save_state(s)


def get_dep(name):
    dep = load_state().get(name)
    if not dep:
        sys.exit(f"No deployment named '{name}'. See: e2e-llm ls")
    dep.setdefault("cloud", "e2e")
    return dep


def endpoint_root(dep):
    if dep["cloud"] == "brev":
        return f"http://localhost:{dep['local_port']}"
    ip = dep["ip"]
    return f"https://{ip.replace('.', '-')}.sslip.io" if dep["tls"] else f"http://{ip}"


def fetch_status(dep):
    if dep["cloud"] == "brev":
        try:
            return brev_backend().status_json(dep["instance"])
        except BrevError:
            return None
    if not dep.get("ip"):
        return None
    try:
        r = requests.get(endpoint_root(dep) + "/_e2e_llm/status", timeout=10)
        return r.json() if r.ok else None
    except (requests.RequestException, ValueError):
        return None


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fmt_dur(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def read_ssh_key(path):
    candidates = [Path(path).expanduser()] if path else [
        Path.home() / ".ssh" / n for n in ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub")]
    for p in candidates:
        if p.is_file():
            return p.read_text().strip()
    sys.exit("No SSH public key found. E2E requires one: run `ssh-keygen -t ed25519` "
             "or pass --ssh-key PATH.")


def e2e_client(args):
    return E2EClient.from_env(getattr(args, "location", None))


# --- plans ---------------------------------------------------------------
def cmd_plans(args):
    if args.cloud == "brev":
        print(brev_backend().search(args.filter))
        print("Use:  e2e-llm up --cloud brev --gpu L40S   (or --type <TYPE> from above)")
        return
    client = e2e_client(args)
    plans = [p for p in client.list_plans(os=args.os, osversion=args.osversion,
                                          category=args.category) if is_gpu_plan(p)]
    if args.filter:
        plans = [p for p in plans if args.filter.lower() in json.dumps(p).lower()]
    plans.sort(key=lambda p: (p.get("specs") or {}).get("price_per_hour") or 1e9)
    if not plans:
        print("No GPU plans found for these filters in", client.location,
              "- try --location Chennai, or a different --osversion.")
        return
    print(f"{'PLAN':58} {'IMAGE':28} {'RAM':>6} {'Rs/hr':>8}  STOCK")
    for p in plans:
        s = p.get("specs") or {}
        stock = "yes" if p.get("available_inventory_status", True) else "no"
        print(f"{p.get('plan', ''):58} {p.get('image', ''):28} {str(s.get('ram', '')):>6} "
              f"{s.get('price_per_hour', ''):>8}  {stock}")
    print("\nUse:  e2e-llm up --plan <PLAN> --model <hf-model-id>")


# --- up ------------------------------------------------------------------
def cmd_up(args):
    if args.name in load_state():
        sys.exit(f"Deployment '{args.name}' already exists. Use --name, or `e2e-llm down {args.name}`.")
    if args.cloud == "brev" and args.self_destruct:
        sys.exit("--self-destruct is E2E-only. On Brev, `e2e-llm connect` stops the instance when idle.")
    if args.cloud == "e2e" and not args.plan:
        sys.exit("--plan is required for E2E. List them with `e2e-llm plans`.")

    api_key = "sk-e2e-" + secrets.token_urlsafe(32)
    node_name = f"e2e-llm-{args.name}-{secrets.token_hex(2)}"
    served = args.served_name or args.model.split("/")[-1]
    common = dict(node_name=node_name, model=args.model, served_name=served, api_key=api_key,
                  idle_minutes=args.idle, extra_args=args.vllm_args,
                  hf_token=args.hf_token or os.environ.get("HF_TOKEN", ""),
                  vllm_version=args.vllm_version)
    dep = {"cloud": args.cloud, "model": args.model, "served_name": served, "api_key": api_key,
           "idle_minutes": args.idle, "created": int(time.time())}
    (up_brev if args.cloud == "brev" else up_e2e)(args, dep, common, node_name)


def up_e2e(args, dep, common, node_name):
    client = e2e_client(args)
    image = args.image
    if not image:
        match = [p for p in client.list_plans(os=args.os, osversion=args.osversion)
                 if p.get("plan") == args.plan]
        if not match:
            sys.exit(f"Plan '{args.plan}' not found in {client.location}. "
                     "Run `e2e-llm plans`, or pass --image explicitly.")
        image = match[0]["image"]
    if args.self_destruct:
        log("WARNING: --self-destruct stores your E2E API token on the node (root-only file) "
            "so it can delete itself. Use a dedicated token you can revoke.")
    script = render_start_script(**common, tls=not args.no_tls,
                                 self_destruct_creds=client.creds() if args.self_destruct else None)
    body = {
        "label": "e2e-llm", "name": node_name, "plan": args.plan, "image": image,
        "ssh_keys": [read_ssh_key(args.ssh_key)], "start_scripts": [script],
        "disable_password": True, "backups": False, "default_public_ip": True,
        "is_ipv6_availed": False, "is_encryption_required": False,
        "isEncryptionEnabled": False, "enable_bitninja": False, "is_saved_image": False,
        "saved_image_template_id": None, "ngc_container_id": None, "number_of_instances": 1,
    }
    if args.security_group:
        body["security_group_id"] = args.security_group

    log(f"Creating node {node_name} ({args.plan}, {image}) in {client.location}...")
    node = client.create_node(body)
    dep.update(node_id=node["id"], node_name=node_name, plan=args.plan, tls=not args.no_tls,
               location=client.location, self_destruct=args.self_destruct,
               ip=node.get("public_ip_address") or None, price=node.get("price"))
    put_dep(args.name, dep)
    log(f"Node {node['id']} created ({node.get('price', 'price n/a')}). Billing has started.")
    try:
        wait_node_running(args.name, dep, client)
        wait_phase_ready(dep)
    except KeyboardInterrupt:
        sys.exit(f"\nStopped waiting. The node is still running and billing. "
                 f"Check with `e2e-llm status {args.name}`, remove with `e2e-llm down {args.name}`.")
    print_usage(args.name, dep)
    if args.watch:
        watch_loop(args.name)


def up_brev(args, dep, common, node_name):
    b = brev_backend()
    script = wrap_for_brev(render_start_script(**common, tls=False))
    instance = node_name
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
        f.write(script)
    os.chmod(f.name, 0o600)
    gpu = None if args.type else (args.gpu or "L40S")
    log(f"Creating Brev instance {instance} ({args.type or gpu})... (brev waits until it boots)")
    dep.update(instance=instance, gpu=args.type or gpu, local_port=args.port, tls=False)
    put_dep(args.name, dep)
    try:
        b.create(instance, f.name, instance_type=args.type, gpu_name=gpu, min_vram=args.min_vram)
    except BrevError:
        s = load_state(); s.pop(args.name, None); save_state(s)
        raise
    finally:
        os.unlink(f.name)
    log("Instance up. Installing vLLM and downloading the model...")
    try:
        wait_phase_ready(dep)
    except KeyboardInterrupt:
        sys.exit(f"\nStopped waiting. The instance keeps running and billing. "
                 f"`e2e-llm status {args.name}` / `e2e-llm down {args.name}`.")
    print_usage(args.name, dep)
    if args.watch:
        connect_loop(args.name)


def wait_node_running(name, dep, client):
    t0 = time.time()
    while True:
        n = client.get_node(dep["node_id"])
        status = n.get("status")
        if n.get("public_ip_address"):
            dep["ip"] = n["public_ip_address"]
        if status == "Running" and dep.get("ip"):
            break
        if time.time() - t0 > NODE_TIMEOUT:
            sys.exit(f"Node not Running after {fmt_dur(NODE_TIMEOUT)} (status: {status}).")
        log(f"Node status: {status}")
        time.sleep(POLL)
    put_dep(name, dep)
    log(f"Node running at {dep['ip']}. Installing driver/vLLM and downloading the model "
        "(often 10-25 min on first boot)...")


def wait_phase_ready(dep):
    t0, last = time.time(), None
    where = f"brev shell {dep['instance']}" if dep["cloud"] == "brev" else f"ssh root@{dep['ip']}"
    while time.time() - t0 < READY_TIMEOUT:
        st = fetch_status(dep)
        phase = (st or {}).get("phase", "booting")
        if phase != last:
            log(f"Phase: {phase}")
            last = phase
        if phase == "ready":
            return
        if phase.startswith("failed"):
            sys.exit(f"Setup failed. Run `{where}` and read /var/log/e2e-llm-install.log")
        time.sleep(POLL)
    sys.exit(f"Not ready after {fmt_dur(READY_TIMEOUT)}. Still running and billing: "
             f"`{where}` then `sudo tail -50 /var/log/e2e-llm-install.log`")


def print_usage(name, dep):
    base = endpoint_root(dep) + "/v1"
    if dep["cloud"] == "brev":
        how = (f"Run `e2e-llm connect {name}` to open the tunnel at {base}. It stops the\n"
               f"instance after {dep['idle_minutes']} idle min (storage-only billing; "
               f"`connect` restarts it next time).")
    elif dep.get("self_destruct"):
        how = f"The node deletes itself after {dep['idle_minutes']} idle min."
    else:
        how = f"Keep `e2e-llm watch {name}` running to delete it after {dep['idle_minutes']} idle min."
    print(f"""
Endpoint ready.

  OPENAI_BASE_URL={base}
  OPENAI_API_KEY={dep['api_key']}
  model: {dep['served_name']}

  curl {base}/chat/completions \\
    -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \\
    -d '{{"model": "{dep['served_name']}", "messages": [{{"role": "user", "content": "Hello"}}]}}'

{how}
Show these again: e2e-llm env {name}     Remove for good: e2e-llm down {name}
""")


# --- idle handling -------------------------------------------------------
def idle_action(name, dep):
    if dep["cloud"] == "brev":
        log("Idle limit reached; stopping Brev instance (disk is kept, storage-only billing).")
        brev_backend().stop(dep["instance"])
        dep["stopped"] = True
        put_dep(name, dep)
    else:
        log("Idle limit reached; deleting node.")
        do_down(name)


def watch_loop(name, on_tick=None):
    dep = get_dep(name)
    limit = dep["idle_minutes"] * 60
    verb = "stops the instance" if dep["cloud"] == "brev" else "deletes the node"
    log(f"Watching '{name}'. {verb[0].upper() + verb[1:]} after {dep['idle_minutes']} idle min. "
        "Ctrl-C to stop watching.")
    misses = 0
    while True:
        if on_tick:
            on_tick()
        st = fetch_status(dep)
        if st is None:
            misses += 1
            if misses % 4 == 1:
                log("Status unreachable (booting, or network issue).")
        else:
            misses = 0
            idle = st.get("idle_seconds", 0)
            log(f"phase={st.get('phase')} idle={fmt_dur(idle)}/{fmt_dur(limit)}")
            if limit and idle >= limit:
                idle_action(name, dep)
                return
        time.sleep(60)


def connect_loop(name):
    """Brev: start if stopped, wait ready, tunnel to localhost, stop when idle."""
    dep = get_dep(name)
    if dep["cloud"] != "brev":
        sys.exit("`connect` is for Brev deployments. For E2E use the printed https URL.")
    b = brev_backend()
    state = b.state(dep["instance"])
    if state is None:
        sys.exit(f"Brev instance {dep['instance']} no longer exists. `e2e-llm down {name}` to forget it.")
    if "STOP" in state:
        log(f"Starting stopped instance {dep['instance']} (model is cached on disk)...")
        b.start(dep["instance"])
        dep["stopped"] = False
        put_dep(name, dep)
        wait_phase_ready(dep)

    holder = {}

    def ensure_tunnel():
        p = holder.get("p")
        if p is None or p.poll() is not None:
            if p is not None:
                log("Tunnel dropped; reopening.")
            holder["p"] = b.port_forward(dep["instance"], dep["local_port"])

    ensure_tunnel()
    print(f"\nTunnel open: export OPENAI_BASE_URL={endpoint_root(dep)}/v1 "
          f"OPENAI_API_KEY={dep['api_key']}\n")
    try:
        watch_loop(name, on_tick=ensure_tunnel)
    except KeyboardInterrupt:
        print(f"\nTunnel closed. Instance is still RUNNING and billing. "
              f"`e2e-llm stop {name}` to pause it.")
    finally:
        if holder.get("p") and holder["p"].poll() is None:
            holder["p"].terminate()


# --- other commands --------------------------------------------------------
def do_down(name):
    dep = get_dep(name)
    if dep["cloud"] == "brev":
        brev_backend().delete(dep["instance"])
        log(f"Deleted Brev instance {dep['instance']}.")
    else:
        client = E2EClient.from_env(dep.get("location"))
        try:
            client.delete_node(dep["node_id"])
            log(f"Deleted node {dep['node_id']} ({dep['node_name']}).")
        except E2EError as e:
            if "404" not in str(e):
                raise
            log("Node already gone.")
    s = load_state(); s.pop(name, None); save_state(s)


def cmd_down(args):
    dep = get_dep(args.name)
    what = dep.get("instance") or f"{dep['node_name']} ({dep.get('ip')})"
    if not args.yes:
        ok = input(f"Delete {what} permanently? Cached model and data are lost. [y/N] ")
        if ok.strip().lower() != "y":
            return
    do_down(args.name)


def cmd_stop(args):
    dep = get_dep(args.name)
    if dep["cloud"] != "brev":
        sys.exit("E2E bills stopped nodes, so e2e-llm deletes instead: `e2e-llm down`.")
    brev_backend().stop(dep["instance"])
    dep["stopped"] = True
    put_dep(args.name, dep)
    log(f"Stopped {dep['instance']}. `e2e-llm connect {args.name}` starts it again.")


def cmd_status(args):
    dep = get_dep(args.name)
    if dep["cloud"] == "brev":
        state = brev_backend().state(dep["instance"])
        st = fetch_status(dep) if state and "RUNNING" in state else {}
        print(f"{args.name}: Brev {dep['instance']} {state or 'GONE'}  ({dep['gpu']})")
    else:
        n = E2EClient.from_env(dep.get("location")).get_node(dep["node_id"])
        st = fetch_status(dep) or {}
        print(f"{args.name}: node {dep['node_id']} {n.get('status')} at {dep.get('ip')}  "
              f"({dep['plan']})  price: {n.get('price') or dep.get('price')}")
    st = st or {}
    print(f"  model: {dep['model']}   phase: {st.get('phase', 'unreachable')}")
    if st:
        print(f"  idle: {fmt_dur(st.get('idle_seconds', 0))} of "
              f"{fmt_dur(st.get('idle_limit_seconds', 0))}")
    print(f"  created {fmt_dur(time.time() - dep['created'])} ago")


def cmd_ls(args):
    state = load_state()
    if not state:
        print("No deployments.")
    for name, d in state.items():
        where = d.get("instance") or f"node={d.get('node_id')} ip={d.get('ip') or '-'}"
        print(f"{name:12} {d.get('cloud', 'e2e'):5} {where:40} {d['model']}")


def cmd_env(args):
    dep = get_dep(args.name)
    print(f"export OPENAI_BASE_URL={endpoint_root(dep)}/v1")
    print(f"export OPENAI_API_KEY={dep['api_key']}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="e2e-llm", description=__doc__)
    p.add_argument("--location", help="E2E region (default $E2E_LOCATION or Delhi)")
    sub = p.add_subparsers(dest="cmd", required=True)
    default_cloud = os.environ.get("E2E_LLM_CLOUD", "e2e")

    sp = sub.add_parser("plans", help="list GPU plans/types with hourly price")
    sp.add_argument("--cloud", choices=["e2e", "brev"], default=default_cloud)
    sp.add_argument("--os", default="Ubuntu")
    sp.add_argument("--osversion", default="22.04")
    sp.add_argument("--category")
    sp.add_argument("--filter", help="substring / GPU name, e.g. L4, L40S, H100")
    sp.set_defaults(fn=cmd_plans)

    sp = sub.add_parser("up", help="create a GPU machine serving a model")
    sp.add_argument("--cloud", choices=["e2e", "brev"], default=default_cloud)
    sp.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="Hugging Face model id")
    sp.add_argument("--name", default="llm", help="local name for this deployment")
    sp.add_argument("--served-name", help="model name clients send (default: last part of --model)")
    sp.add_argument("--idle", type=int, default=30, help="idle minutes before shutdown (0 = never)")
    sp.add_argument("--watch", action="store_true",
                    help="stay running and shut down when idle (Brev: also opens the tunnel)")
    sp.add_argument("--hf-token", help="for gated models (default $HF_TOKEN)")
    sp.add_argument("--vllm-args", default="--max-model-len 8192 --gpu-memory-utilization 0.90",
                    help="extra `vllm serve` flags")
    sp.add_argument("--vllm-version", default="", help="pin a vLLM version")
    g = sp.add_argument_group("E2E Networks")
    g.add_argument("--plan", help="plan SKU from `e2e-llm plans`")
    g.add_argument("--self-destruct", action="store_true",
                   help="node deletes itself when idle (puts your E2E token on the node)")
    g.add_argument("--image", help="OS image (default: looked up from the plan)")
    g.add_argument("--os", default="Ubuntu")
    g.add_argument("--osversion", default="22.04")
    g.add_argument("--ssh-key", help="public key file (default ~/.ssh/id_ed25519.pub etc.)")
    g.add_argument("--no-tls", action="store_true", help="plain HTTP on port 80 (not recommended)")
    g.add_argument("--security-group", type=int, help="security group id (must allow 80 and 443)")
    g = sp.add_argument_group("NVIDIA Brev")
    g.add_argument("--gpu", help="GPU name filter, e.g. L40S (default L40S)")
    g.add_argument("--type", help="exact Brev instance type, e.g. l40s-48gb.1x")
    g.add_argument("--min-vram", type=int, help="minimum VRAM per GPU in GB")
    g.add_argument("--port", type=int, default=8000, help="local port for the tunnel (default 8000)")
    sp.set_defaults(fn=cmd_up)

    for name, fn, h in (("status", cmd_status, "show machine state, setup phase and idle time"),
                        ("watch", lambda a: watch_loop(a.name), "shut down once idle"),
                        ("connect", lambda a: connect_loop(a.name),
                         "Brev: start if stopped, tunnel to localhost, stop when idle"),
                        ("stop", cmd_stop, "Brev: stop now (keeps disk and cached model)"),
                        ("env", cmd_env, "print OPENAI_* exports"),
                        ("down", cmd_down, "delete permanently")):
        sp = sub.add_parser(name, help=h)
        sp.add_argument("name", nargs="?", default="llm")
        if name == "down":
            sp.add_argument("-y", "--yes", action="store_true")
        sp.set_defaults(fn=fn)
    sub.add_parser("ls", help="list local deployments").set_defaults(fn=cmd_ls)

    args = p.parse_args(argv)
    try:
        args.fn(args)
    except E2EError as e:
        sys.exit(f"E2E API error: {e}")
    except BrevError as e:
        sys.exit(f"Brev error: {e}")


if __name__ == "__main__":
    main()
