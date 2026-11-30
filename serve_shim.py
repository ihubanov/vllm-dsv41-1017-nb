"""The platform custom-model-server shim.

the platform sends traffic + health checks to :8080. vLLM takes ~10-15 min to load the 1017 NVFP4 (429 GB),
during which its own /health is not up yet. This shim binds :8080 immediately so the platform health probe
stays green through the load, and transparently proxies every request to vLLM on :8000 (streaming aware).
"""
import os

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

VLLM = os.environ.get("VLLM_URL", "http://127.0.0.1:8000")
app = FastAPI()
client = httpx.AsyncClient(timeout=httpx.Timeout(3600, connect=10))

_HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}


@app.get("/health")
async def health():
    # 200 immediately so the platform keeps the pod alive while vLLM loads; readiness is reported in the body.
    try:
        ready = (await client.get(f"{VLLM}/health", timeout=3)).status_code == 200
    except httpx.HTTPError:
        ready = False
    return {"status": "ok", "vllm_ready": ready}


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"])
async def proxy(path: str, request: Request):
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP}
    req = client.build_request(request.method, f"{VLLM}/{path}", content=body,
                               headers=headers, params=request.query_params)
    try:
        r = await client.send(req, stream=True)
    except httpx.HTTPError as e:
        raise HTTPException(503, f"model not ready: {e}")
    out_headers = {k: v for k, v in r.headers.items() if k.lower() not in _HOP}
    return StreamingResponse(r.aiter_raw(), status_code=r.status_code, headers=out_headers,
                             background=BackgroundTask(r.aclose))
