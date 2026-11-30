#!/usr/bin/env python3
"""The platform custom-model-server entrypoint (SERVE mode — not the notebook).

Runs the patched vLLM (v0.32.0 + engram #61530) as a plain model server for a platform v1.15
"Data Volume" deployment: vLLM on :8000 reading the weights from the read-only DV that the platform mounts at
/data-volume (no copy), behind serve_shim on :8080 (the platform's traffic + health port). No Jupyter.

Tune via the deployment's env_vars (all optional):
  MODEL (default /data-volume), SERVED_NAME, TP, GPU_UTIL, MAX_LEN, MAX_SEQS, SERVE_ARGS (appended).
Logs go to stdout (the platform workload logs).
"""
import os
import shlex
import subprocess
import threading
import time

import uvicorn

MODEL = os.environ.get("MODEL", "/data-volume")

cache = "/tmp/.cache"
for k, v in {"XDG_CACHE_HOME": cache, "VLLM_CACHE_ROOT": cache + "/vllm",
             "TRITON_CACHE_DIR": cache + "/triton", "FLASHINFER_WORKSPACE_BASE": cache}.items():
    os.environ.setdefault(k, v)


def serve():
    args = [
        "vllm", "serve", MODEL,
        "--host", "127.0.0.1", "--port", "8000",
        "--served-model-name", os.environ.get("SERVED_NAME", "nvidia/DeepSeek-V4.1-Flash-1017-NVFP4"),
        "--tensor-parallel-size", os.environ.get("TP", "2"),
        "--tokenizer-mode", "deepseek_v41",
        "--max-model-len", os.environ.get("MAX_LEN", "1048576"),
        "--gpu-memory-utilization", os.environ.get("GPU_UTIL", "0.9"),
        "--max-num-seqs", os.environ.get("MAX_SEQS", "32"),
        "--max-num-batched-tokens", "8192",
        "--enable-prefix-caching",
        "--trust-remote-code",
        "--reasoning-parser", "deepseek_v41",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "deepseek_v41",
        "--enable-prompt-tokens-details",
    ] + shlex.split(os.environ.get("SERVE_ARGS", ""))
    while True:
        print("[start-serve] launching: " + " ".join(args), flush=True)
        rc = subprocess.call(args)
        print(f"[start-serve] vllm exited {rc}; restarting in 15s", flush=True)
        time.sleep(15)


threading.Thread(target=serve, daemon=True).start()
uvicorn.run("serve_shim:app", host="0.0.0.0", port=8080, app_dir="/app", timeout_keep_alive=75)
