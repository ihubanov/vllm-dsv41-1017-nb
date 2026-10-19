# Expose vLLM (:8000) through Jupyter at <base_url>/vllm/ (and generic <base_url>/proxy/8000/).
c.ServerProxy.servers = {
    "vllm": {
        "port": 8000,
        "absolute_url": False,
        "launcher_entry": {"enabled": False},
        "timeout": 600,
    }
}
c.ServerApp.allow_origin = "*"
