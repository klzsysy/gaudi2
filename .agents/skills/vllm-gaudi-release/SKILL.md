---
name: vllm-gaudi-release
description: >-
  Post-acceptance release runbook for vllm-gaudi on Intel Gaudi2. Use after
  human acceptance passes and before committing code: builds and verifies the
  Docker image (version, model-suffix, and latest tags), pushes to the internal
  staging registry first, stops the running server vLLM and validates the new
  Docker image live on the Gaudi2 server, then pushes to Docker Hub, commits
  and pushes repositories, and leaves the server vllm-gaudi checkout cleanly
  synced with origin/main.
---

# vllm-gaudi Post-Acceptance Release & Docker Verification

Follow this workflow whenever a `vllm-gaudi` optimization or release receives explicit human acceptance and is ready to be finalized and committed.

## 0. Secret & Privacy Guardrails

- Load server SSH targets, paths, and internal staging registry credentials **only** from the local gitignored [`comfyui-hpu/deployment/gaudi.env`](../../../comfyui-hpu/deployment/gaudi.env) (see placeholder template [`gaudi.env.example`](../../../comfyui-hpu/deployment/gaudi.env.example)) and optional gitignored `vllm-gaudi/.make.env`.
- **Never** write real private registry domains, internal IPs, usernames, passwords, tokens, or absolute `<SERVER_HOME>` paths into tracked files (including this skill, `Makefile`, `README.md`, `PROGRESS.md`, `BENCHMARKS.md`, or commit messages).
- Always pass Docker registry passwords via `--password-stdin`, never as CLI flags or echoed output.

## 1. Build & Offline-Verify Docker Image (Before Committing)

Ensure all candidate changes in `vllm-gaudi` are staged (or ready in the working tree) and `Makefile` defaults produce all required tags (`$(TAG)`, `$(TAG)-$(MODEL_SUFFIX)` such as `gaudi2-1.24.2-qwen4`, and `latest`).

```bash
source comfyui-hpu/deployment/gaudi.env
cd ../vllm-gaudi

make build verify STAGING_IMAGE="${INTERNAL_DOCKER_REPO}"
```

Confirm `make verify` passes cleanly (shell syntax, 27 Stage 0 TPC-C kernels, >=60 Direct `.o` kernels, `_vllm_qwen4_direct.so` import, and vLLM entry points).

## 2. Push to Internal Staging Registry First

Push to the fast internal staging registry before touching Docker Hub:

```bash
printf '%s\n' "${INTERNAL_DOCKER_PASSWORD}" | \
  docker login "${INTERNAL_DOCKER_REGISTRY}" -u "${INTERNAL_DOCKER_USER}" --password-stdin

make push-staging STAGING_IMAGE="${INTERNAL_DOCKER_REPO}"
```

## 3. Stop Running vLLM & Validate Latest Docker Image on Gaudi2 Server

On the Gaudi2 server, stop any running vLLM service (both Docker container and bare-metal `qwen4.sh`), pull the newly staged image from `${INTERNAL_DOCKER_REPO}`, and start it live on `:8000`:

```bash
ssh "${GAUDI_SSH_TARGET}" '
  set -euo pipefail
  docker stop -t 30 vllm-gaudi 2>/dev/null || true
  docker rm -f vllm-gaudi 2>/dev/null || true
  ~/vllm-hpu/qwen4.sh stop 2>/dev/null || true
'
```

Login on the server if needed (via stdin), pull `${INTERNAL_DOCKER_REPO}:${TAG}` (and tag `:gaudi2-1.24.2-qwen4` / `:latest` / `docker.io/klzsysy/vllm-gaudi:${TAG}` locally), and launch the container on Card 1 (`HABANA_VISIBLE_MODULES=6`) mounting the FP8 model and persistent cache (`~/.cache/vllm-gaudi-qwen4:/cache/vllm-gaudi-qwen4`). Use `--shm-size=16g` (not `--ipc=host`) so `root`-owned `/dev/shm/mem_usage_accel*` files never leak into host `/dev/shm` and break `hl-smi` memory reporting for non-root host HPU services (such as ComfyUI-Gaudi under Linux `fs.protected_regular=2`):

```bash
ssh "${GAUDI_SSH_TARGET}" "
  set -euo pipefail
  docker pull '${INTERNAL_DOCKER_REPO}:${TAG}'
  docker tag '${INTERNAL_DOCKER_REPO}:${TAG}' 'docker.io/klzsysy/vllm-gaudi:${TAG}'
  docker tag '${INTERNAL_DOCKER_REPO}:${TAG}' 'docker.io/klzsysy/vllm-gaudi:${TAG}-qwen4'
  docker tag '${INTERNAL_DOCKER_REPO}:${TAG}' 'docker.io/klzsysy/vllm-gaudi:latest'
  docker run -d --name vllm-gaudi --restart unless-stopped \
    --device=/dev/accel:/dev/accel \
    --device=/dev/infiniband:/dev/infiniband \
    --shm-size=16g --cap-add=SYS_NICE --ulimit memlock=-1:-1 \
    -p 0.0.0.0:8000:8000 \
    -e HABANA_VISIBLE_MODULES=6 \
    -e MODEL_PATH=/models/local \
    -e SERVED_MODEL_NAME=Qwen4-35B-A3B \
    -e MAX_MODEL_LEN=1048576 \
    -e MAX_NUM_SEQS=12 \
    -e MTP_TOKENS=2 \
    -e CACHE_BASE=/cache/vllm-gaudi-qwen4 \
    -v \"\${HOME}/models/Qwen4-35B-A3B-Gaudi2-FP8:/models/local:ro\" \
    -v \"\${HOME}/.cache/vllm-gaudi-qwen4:/cache/vllm-gaudi-qwen4\" \
    -v \"\${HOME}/.cache/huggingface:/root/.cache/huggingface\" \
    'docker.io/klzsysy/vllm-gaudi:${TAG}'
"
```

### Live Container Verification Checklist

1. Wait until `http://127.0.0.1:8000/health` returns `200 OK` and inspect `docker logs vllm-gaudi`:
   - Direct 3-Engine initialized cleanly (reusing persisted MME descriptors under `/cache/vllm-gaudi-qwen4/mme_descs`)
   - Expected KV cache size, FP8 shadow pool size, and `VLLM_HPU_PREFILL_SCHEDULE_INTERVAL`
   - Zero `ERROR` / `Traceback` / unexpected fallback warnings
2. Run warmup (`docker exec vllm-gaudi python3 /workspace/vllm-gaudi/examples/warmup_qwen4_server.py --base-url http://127.0.0.1:8000`) and smoke-test `/v1/models`, `/v1/chat/completions` (Thinking OFF & ON), and `/v1/responses`.
3. **If any issue occurs**: fix the code or `Dockerfile.gaudi2`, return to **Step 1**, rebuild, re-push to internal staging, and re-verify before committing.

## 4. Push Verified Image to Docker Hub

Only after live container verification passes on the Gaudi2 server, publish all tags (`$(TAG)`, `$(TAG)-$(MODEL_SUFFIX)`, `latest`) to Docker Hub:

```bash
cd ../vllm-gaudi
make push-public
```

## 5. Privacy Audit, Commit & Push Repositories

1. Audit staged diffs across `vllm-gaudi`, `gaudi2`, and any sibling repos to ensure zero private domains, IPs, credentials, tokens, or absolute `<SERVER_HOME>` paths.
2. Commit and `git push origin main` for `vllm-gaudi` (and sibling repos if modified).
3. Update `gaudi2/vllm-hpu/PROGRESS.md`, `BENCHMARKS.md`, and server `<SERVER_HOME>/vllm-hpu/.run/deployed-version.json` to `accepted_committed` with final commit SHAs and Docker image ID/digest, then commit and `git push origin main` for `gaudi2`.

## 6. Cleanly Sync Server `vllm-gaudi` Checkout

After pushing commits, ensure `<SERVER_HOME>/vllm-hpu/vllm-gaudi` is cleanly synced to `origin/main` with zero dirty tracked or untracked source files (while preserving gitignored `build/hpu/`):

```bash
ssh "${GAUDI_SSH_TARGET}" '
  set -euo pipefail
  cd ~/vllm-hpu/vllm-gaudi
  git fetch origin main
  git checkout main
  git reset --hard origin/main
  git clean -fd
  git status --short
  git rev-parse HEAD
'
```

Verify:
- `git status --short` is empty (clean working tree).
- `git rev-parse HEAD` matches local `vllm-gaudi` `HEAD`.
- Any temporary dev checkout (e.g. `~/vllm-hpu/vllm-gaudi-dev`) is removed once no longer needed.
- `docker ps` shows `vllm-gaudi` healthy on `:8000` and `hl-smi` shows the idle card clean.
