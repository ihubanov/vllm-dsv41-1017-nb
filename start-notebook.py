#!/usr/bin/env python3
"""The platform notebook entrypoint: start vLLM in the background, then exec Jupyter in the foreground.

Mirrors jupyter docker-stacks' start-notebook.py contract (NOTEBOOK_ARGS, JUPYTER_PORT, extra argv,
NB_PREFIX) so it works however the platform launches the notebook. vLLM settings mirror the prod DeepSeek
serve; override without a rebuild via /home/jovyan/.serve.env (KEY=VALUE lines):
  MODEL, SERVED_NAME, TP, SERVE_ARGS (appended), SERVE_DISABLE=1 (Jupyter only);
  any other KEY=VALUE is exported as an environment variable for vLLM.
Logs: /home/jovyan/.vllm-serve.log (on the DV, survives restarts).
"""
import os, shlex, subprocess, sys

HOME = os.environ.get("HOME", "/home/jovyan")
cfg = {
    "MODEL": HOME,
    "SERVED_NAME": "DeepSeek-V4.1-Flash-1017",
    "TP": "2",
    "SERVE_ARGS": "",
    "SERVE_DISABLE": "0",
}
env_file = os.path.join(HOME, ".serve.env")
if os.path.isfile(env_file):
    for line in open(env_file):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            k, v = k.strip(), v.strip()
            if k in cfg:
                cfg[k] = v
            else:
                os.environ[k] = v  # any other key is exported to vLLM's environment

cache = os.path.join(HOME, ".cache")
os.environ.setdefault("XDG_CACHE_HOME", cache)
os.environ.setdefault("VLLM_CACHE_ROOT", os.path.join(cache, "vllm"))
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(cache, "triton"))
os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", cache)

if cfg["SERVE_DISABLE"] != "1":
    cmd = [
        "vllm", "serve", cfg["MODEL"],
        "--host", "0.0.0.0", "--port", "8000",
        "--served-model-name", cfg["SERVED_NAME"],
        "--tensor-parallel-size", cfg["TP"],
        "--tokenizer-mode", "deepseek_v41",
        "--max-model-len", "1048576",
        "--gpu-memory-utilization", "0.9",
        "--max-num-seqs", "32",
        "--max-num-batched-tokens", "8192",
        "--enable-prefix-caching",
        "--trust-remote-code",
        "--reasoning-parser", "deepseek_v41",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "deepseek_v41",
        "--enable-prompt-tokens-details",
    ] + shlex.split(cfg["SERVE_ARGS"])
    log = open(os.path.join(HOME, ".vllm-serve.log"), "ab", buffering=0)
    log.write(("\n===== start: " + " ".join(cmd) + "\n").encode())
    subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

# the platform passes its own Jupyter flags (e.g. --ip=0.0.0.0) as argv; traitlets rejects duplicates,
# so a default is only added when the caller didn't already set that option.
extra = shlex.split(os.environ.get("NOTEBOOK_ARGS", "")) + sys.argv[1:]
# Pin the Jupyter token: the platform mints a new one on every (re)deploy, which breaks API clients
# that use it as a bearer. If the data volume holds ~/.fixed_jupyter_token, it replaces the platform's.
fixed = os.path.join(HOME, ".fixed_jupyter_token")
if os.path.isfile(fixed) and open(fixed).read().strip():
    tok = open(fixed).read().strip()
    extra = [a for a in extra if not a.startswith(("--ServerApp.token=", "--IdentityProvider.token="))]
    extra.append(f"--IdentityProvider.token={tok}")
given = {a.split("=", 1)[0].lstrip("-") for a in extra if a.startswith("--")}
defaults = [("ip", "0.0.0.0"), ("port", os.environ.get("JUPYTER_PORT", "8888")),
            ("ServerApp.root_dir", HOME)]
if os.environ.get("NB_PREFIX"):
    defaults.append(("ServerApp.base_url", os.environ["NB_PREFIX"]))
alias = {"ip": "ServerApp.ip", "port": "ServerApp.port"}
jcmd = ["jupyter", "lab", "--no-browser"]
for k, v in defaults:
    if k not in given and alias.get(k) not in given:
        jcmd.append(f"--{k}={v}")
jcmd += extra
os.execvp(jcmd[0], jcmd)
