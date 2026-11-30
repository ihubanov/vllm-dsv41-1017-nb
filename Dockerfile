# DeepSeek-V4.1-Flash-1017 NVFP4 (LibertAIDAI) serving image for a platform *notebook*.
#
# Why: the 1017 NVFP4 checkpoints store the Engram tables as MXFP4 (uint8 [rows,128]).
# OI's vLLM (deepseekv41-flash-0909) and upstream v0.32.0 only load FP8 [rows,256] ->
# "engram shard (N,128) does not fit param (N,256)". Support is vllm-project/vllm#61530 (unmerged),
# which touches ONE runtime file. We overlay that file on v0.32.0 (whose engram.py is byte-identical
# to the PR base), gated by sha256 so a different base can never silently get the overlay.
#
# Runs as a platform notebook: the notebook mounts the weights DV at /home/jovyan, so vLLM reads
# the 429 GB in place (no copy). start-notebook.py launches vLLM on :8000, then Jupyter on :8888;
# jupyter-server-proxy exposes vLLM at <notebook>/proxy/8000/.
FROM vllm/vllm-openai:v0.32.0

USER root
ENV DEBIAN_FRONTEND=noninteractive
RUN ln -sf "$(command -v python3)" /usr/local/bin/python \
 && apt-get update && apt-get install -y --no-install-recommends build-essential tini curl \
 && rm -rf /var/lib/apt/lists/*

# ── #61530 overlay, gated ────────────────────────────────────────────────────────────────────────────
ARG ENGRAM_BASE_SHA=80d6f14973c99be431029e0fba4a6a784a428501bd6ba1726cff0879e0e1627f
ARG ENGRAM_PR_SHA=76c23fccd091a9f649424af7128c4c1f70e4bf467c5a5e7e181f7895597e4eb1
COPY engram.py /tmp/engram_pr61530.py
RUN set -e; F=$(python -c "import vllm,os;print(os.path.join(os.path.dirname(vllm.__file__),'models/deepseek_v41/common/engram.py'))"); \
    echo "$ENGRAM_BASE_SHA  $F" | sha256sum -c - ; \
    echo "$ENGRAM_PR_SHA  /tmp/engram_pr61530.py" | sha256sum -c - ; \
    cp /tmp/engram_pr61530.py "$F" && rm /tmp/engram_pr61530.py && \
    python -c "import vllm.models.deepseek_v41.common.engram as e, inspect; s=inspect.getsource(e); assert 'mxfp4' in s; print('engram overlay OK')"

# ── Jupyter (the platform notebook contract) + proxy to vLLM ─────────────────────────────────────────────────
RUN python -m pip install --no-cache-dir "jupyterlab>=4" "jupyter-server-proxy==4.6.0" \
 && python -c "import torch,vllm;print('torch',torch.__version__,'vllm',vllm.__version__)"

COPY start-notebook.py /usr/local/bin/start-notebook.py
COPY jupyter_server_config.py /etc/jupyter/jupyter_server_config.py
# the platform launches notebooks as `tini -- start-notebook.sh` (docker-stacks name), ignoring our CMD.
RUN printf '#!/bin/sh\nexec python3 /usr/local/bin/start-notebook.py "$@"\n' > /usr/local/bin/start-notebook.sh \
 && chmod 755 /usr/local/bin/start-notebook.py /usr/local/bin/start-notebook.sh \
 && (useradd --uid 10000 -M -d /home/jovyan jovyan || true)

# the platform runs notebooks as a non-root uid with no passwd entry -> torch/vLLM getpwuid KeyError unless set.
ENV HOME=/home/jovyan USER=jovyan LOGNAME=jovyan JUPYTER_PORT=8888 \
    HF_HUB_OFFLINE=1 VLLM_USE_FLASHINFER_MOE_FP4=1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
WORKDIR /home/jovyan
USER 10000
EXPOSE 8888 8000
ENTRYPOINT ["tini", "-g", "--"]
CMD ["start-notebook.sh"]
