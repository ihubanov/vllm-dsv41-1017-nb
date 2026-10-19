"""Streaming reverse proxy: OICM gateway -> notebook-hosted vLLM (in-cluster).

Env: UPSTREAM  e.g. http://notebook-proxy.ai.cluster.local/<notebook_id>/vllm
     UPSTREAM_AUTH  value for the upstream Authorization header (e.g. "token <jupyter token>")
/health always answers 200 (so the deployment is Ready independent of the notebook);
/ready reflects the upstream vLLM /health.
"""
import os
import aiohttp
from aiohttp import web

UPSTREAM = os.environ["UPSTREAM"].rstrip("/")
AUTH = os.environ.get("UPSTREAM_AUTH", "")
HOP = {"host", "connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade",
       "proxy-authorization", "proxy-authenticate", "authorization", "content-length"}


async def health(_):
    return web.Response(text="ok")


async def ready(request):
    try:
        async with request.app["s"].get(UPSTREAM + "/health", headers=_auth({})) as r:
            return web.Response(status=r.status, text=await r.text())
    except Exception as e:
        return web.Response(status=503, text=str(e))


def _auth(h):
    if AUTH:
        h["Authorization"] = AUTH
    return h


async def forward(request):
    hdrs = _auth({k: v for k, v in request.headers.items() if k.lower() not in HOP})
    body = await request.read()
    async with request.app["s"].request(request.method, UPSTREAM + request.rel_url.path_qs,
                                        headers=hdrs, data=body) as up:
        resp = web.StreamResponse(status=up.status, headers={
            k: v for k, v in up.headers.items() if k.lower() not in HOP and k.lower() != "content-encoding"})
        await resp.prepare(request)
        async for chunk in up.content.iter_any():
            await resp.write(chunk)
        await resp.write_eof()
        return resp


async def _session(app):
    app["s"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
                                     auto_decompress=False)
    yield
    await app["s"].close()


app = web.Application(client_max_size=256 * 2**20)
app.cleanup_ctx.append(_session)
app.router.add_get("/health", health)
app.router.add_get("/ready", ready)
app.router.add_route("*", "/{tail:.*}", forward)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
