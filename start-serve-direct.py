#!/usr/bin/env python3
"""Serve-mode entrypoint, SHIMLESS: vLLM's own OpenAI server bound directly on :8080 (the platform's
traffic + health port) — no proxy/shim in front. Reads the weights from the read-only DV the platform
mounts at /data-volume (no copy). Same patched vLLM (v0.32.0 + engram #61530) as the other images.

Use this to measure/serve without the shim's per-request relay overhead. The platform waits through the
~2-min load (its catalog Data Volume deployments serve vLLM directly the same way). vLLM answers /health
on :8080 once ready.

Tune via env (deployment env_vars): MODEL (default /data-volume), SERVED_NAME, TP, GPU_UTIL, MAX_LEN,
MAX_SEQS, SERVE_ARGS (appended; a later --served-model-name replaces earlier ones, so list all names there).
"""
import os
import shlex
import subprocess
import time

MODEL = os.environ.get("MODEL", "/data-volume")

cache = "/tmp/.cache"
for k, v in {"XDG_CACHE_HOME": cache, "VLLM_CACHE_ROOT": cache + "/vllm",
             "TRITON_CACHE_DIR": cache + "/triton", "FLASHINFER_WORKSPACE_BASE": cache}.items():
    os.environ.setdefault(k, v)

args = [
    "vllm", "serve", MODEL,
    "--host", "0.0.0.0", "--port", "8080",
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
    print("[start-serve-direct] launching: " + " ".join(args), flush=True)
    rc = subprocess.call(args)
    print(f"[start-serve-direct] vllm exited {rc}; restarting in 15s", flush=True)
    time.sleep(15)
