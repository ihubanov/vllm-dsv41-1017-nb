# vllm-dsv41-1017-nb

vLLM v0.32.0 + vllm-project/vllm#61530 (MXFP4-packed Engram tables), packaged as a platform notebook image,
to serve `LibertAIDAI/DeepSeek-V4.1-Flash-1017-NVFP4` from a mounted data volume (2x B300, TP=2).
`proxy/` = tiny streaming reverse proxy (the platform custom-image deployment) giving the notebook-hosted vLLM a
normal gateway endpoint. Built by GitHub Actions -> ghcr.io/ihubanov. Drop the overlay once #61530 is in a release.
