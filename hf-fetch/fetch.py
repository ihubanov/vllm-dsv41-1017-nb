#!/usr/bin/env python3
"""Notebook entrypoint (as start-notebook.sh) that downloads an HF repo INTO the notebook's DV (/home/jovyan, rw).
Built because OICM's HF import gives no logs and the notebook proxy (Jupyter) was down 2026-12-15: everything here
goes to stdout, which the OICM logs API returns (workload_runs(nb) -> logs(run)). Per file: skip if the local size
equals the repo size, else download (resumable). Retries forever on errors. Then prints FETCH DONE and idles.
Repo from env HF_REPO or /home/jovyan/.fetch_repo; default deepseek-ai/DeepSeek-V4.1-Flash-1214."""
import os, sys, time, threading, traceback
from huggingface_hub import HfApi, hf_hub_download
DEST = os.environ.get("FETCH_DEST", os.environ.get("HOME", "/home/jovyan"))
REPO = os.environ.get("HF_REPO") or (open(os.path.join(DEST, ".fetch_repo")).read().strip()
       if os.path.isfile(os.path.join(DEST, ".fetch_repo")) else "deepseek-ai/DeepSeek-V4.1-Flash-1214")
def log(m): print(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + m, flush=True)
def lsize(p):
    try: return os.path.getsize(os.path.join(DEST, p))
    except OSError: return -1
api = HfApi(token=os.environ.get("HF_TOKEN") or None)
while True:
    try:
        files = [f for f in api.list_repo_tree(REPO, recursive=True) if getattr(f, "size", None) is not None]
        break
    except Exception as e: log(f"list error {e!r}; retry in 30s"); time.sleep(30)
total = sum(f.size for f in files)
have = [f for f in files if lsize(f.path) == f.size]
todo = [f for f in files if lsize(f.path) != f.size]
log(f"repo {REPO} -> {DEST}: {len(files)} files {total/1e9:.2f} GB; complete {len(have)} "
    f"({sum(f.size for f in have)/1e9:.2f} GB); to fetch {len(todo)} ({sum(f.size for f in todo)/1e9:.2f} GB)")
for f in todo: log(f"  todo {f.path} local={lsize(f.path)} want={f.size}")
prev = None; stop = False
def ticker():
    global prev
    while not stop:
        time.sleep(60)
        cur = sum(max(lsize(f.path), 0) for f in files)
        # partial downloads live in .cache/huggingface/download/*.incomplete
        inc = 0; d = os.path.join(DEST, ".cache", "huggingface", "download")
        for root, _, fs in os.walk(d):
            for x in fs:
                if x.endswith(".incomplete"):
                    try: inc += os.path.getsize(os.path.join(root, x))
                    except OSError: pass
        got = cur + inc; now = time.time()
        rate = (got - prev[1]) / (now - prev[0]) if prev else 0; prev = (now, got)
        eta = (total - got) / rate / 60 if rate > 0 else -1
        log(f"PROGRESS {got/1e9:.1f}/{total/1e9:.1f} GB ({100*got/total:.1f}%) {rate/1e6:.0f} MB/s eta {eta:.0f} min")
threading.Thread(target=ticker, daemon=True).start()
from concurrent.futures import ThreadPoolExecutor
WORKERS = int(os.environ.get("FETCH_WORKERS", "8"))
def get(job):
    i, f = job
    for attempt in range(1, 1000):
        try:
            log(f"[{i}/{len(todo)}] get {f.path} ({f.size/1e9:.2f} GB) attempt {attempt}")
            hf_hub_download(REPO, f.path, local_dir=DEST, token=os.environ.get("HF_TOKEN") or None)
            if lsize(f.path) == f.size: log(f"[{i}/{len(todo)}] ok {f.path}"); return
            log(f"size mismatch {f.path}: {lsize(f.path)} != {f.size}")
        except Exception as e:
            log(f"ERROR {f.path}: {e!r}"); traceback.print_exc(); sys.stdout.flush()
        time.sleep(min(60, 5 * attempt))
# biggest files first so the two ~101 GB shards don't end up as a serial tail
jobs = sorted(enumerate(todo, 1), key=lambda j: -j[1].size)
with ThreadPoolExecutor(WORKERS) as ex: list(ex.map(get, jobs))
stop = True
bad = [f.path for f in files if lsize(f.path) != f.size]
log(f"FETCH DONE: {len(files)-len(bad)}/{len(files)} files complete; bad={bad}")
while True: time.sleep(3600)
