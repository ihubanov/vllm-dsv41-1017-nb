#!/usr/bin/env python3
"""Throttled HF repo download into the notebook DV (Ivo 2026-12-15: the full-speed fetch saturated the office link).
One file at a time over plain HTTPS with a hard token-bucket cap (FETCH_MBPS, MB/s, default 20 = ~160 Mbit/s),
resuming each file from DEST/<path>.part via Range. Skips files whose local size already matches. Logs to stdout."""
import os, sys, time, requests
from huggingface_hub import HfApi
DEST = os.environ.get("FETCH_DEST", os.environ.get("HOME", "/home/jovyan"))
REPO = os.environ.get("HF_REPO", "deepseek-ai/DeepSeek-V4.1-Flash-1214")
CAP = float(os.environ.get("FETCH_MBPS", "20")) * 1e6
def log(m): print(time.strftime("%Y-%m-%dT%H:%M:%SZ ", time.gmtime()) + m, flush=True)
def lsize(p):
    try: return os.path.getsize(p)
    except OSError: return -1
while True:
    try: files = [f for f in HfApi().list_repo_tree(REPO, recursive=True) if getattr(f, "size", None) is not None]; break
    except Exception as e: log(f"list error {e!r}"); time.sleep(30)
total = sum(f.size for f in files)
todo = [f for f in files if lsize(os.path.join(DEST, f.path)) != f.size]
left = sum(f.size for f in todo)
log(f"THROTTLED {CAP/1e6:.0f} MB/s: {len(files)-len(todo)}/{len(files)} complete; {len(todo)} to fetch, {left/1e9:.1f} GB")
for f in todo: log(f"  todo {f.path} {f.size/1e9:.2f} GB part={max(lsize(os.path.join(DEST, f.path + '.part')),0)/1e9:.2f} GB")
got_total = total - left; t_last = time.time(); b_last = got_total
for i, f in enumerate(todo, 1):
    dst = os.path.join(DEST, f.path); part = dst + ".part"
    os.makedirs(os.path.dirname(dst) or DEST, exist_ok=True)
    for attempt in range(1, 1000):
        try:
            have = max(lsize(part), 0)
            if have > f.size: os.remove(part); have = 0
            if have < f.size:
                log(f"[{i}/{len(todo)}] {f.path} from {have/1e9:.2f}/{f.size/1e9:.2f} GB (attempt {attempt})")
                url = f"https://huggingface.co/{REPO}/resolve/main/{f.path}"
                with requests.get(url, headers={"Range": f"bytes={have}-"}, stream=True, timeout=60) as r:
                    r.raise_for_status()
                    if have and r.status_code != 206: have = 0; open(part, "wb").close()
                    with open(part, "ab") as out:
                        t0 = time.time(); n = 0
                        for chunk in r.iter_content(1 << 20):
                            out.write(chunk); n += len(chunk); got_total += len(chunk)
                            ahead = n / CAP - (time.time() - t0)
                            if ahead > 0: time.sleep(ahead)
                            if time.time() - t_last >= 60:
                                rate = (got_total - b_last) / (time.time() - t_last); t_last = time.time(); b_last = got_total
                                log(f"PROGRESS {got_total/1e9:.1f}/{total/1e9:.1f} GB ({100*got_total/total:.1f}%) "
                                    f"{rate/1e6:.0f} MB/s eta {(total-got_total)/max(rate,1)/60:.0f} min")
            if lsize(part) == f.size: os.replace(part, dst); log(f"[{i}/{len(todo)}] ok {f.path}"); break
            log(f"size mismatch {f.path}: {lsize(part)} != {f.size}")
        except Exception as e: log(f"ERROR {f.path}: {e!r}")
        time.sleep(min(60, 5 * attempt))
bad = [f.path for f in files if lsize(os.path.join(DEST, f.path)) != f.size]
log(f"FETCH DONE: {len(files)-len(bad)}/{len(files)} files complete; bad={bad}")
while True: time.sleep(3600)
