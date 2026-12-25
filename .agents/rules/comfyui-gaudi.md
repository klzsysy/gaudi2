---
trigger: model_decision
description: "ComfyUI Gaudi2 adaptation and ComfyUI-Gaudi optimization delivery workflow, bare-metal vs Docker acceptance (:8189), repository boundaries, and server checkout paths (`comfyui-hpu/`, `$SERVER_COMFYUI_GAUDI`). Apply whenever working on ComfyUI / comfyui-hpu tasks."
---

# ComfyUI Gaudi2 adaptation

Read `comfyui-hpu/README.md`, `comfyui-hpu/PROGRESS.md`, and `comfyui-hpu/ENVIRONMENT.md` before continuing this task.

## Default optimization delivery workflow

Unless the user explicitly specifies otherwise, apply this workflow to optimization tasks across this repository and the sibling ComfyUI-Gaudi repository.

1. Complete the implementation and relevant automated validation.
2. Stage this task's changes in both repositories with `git add`, including code, tests, scripts, documentation, and investigation records as applicable. Keep the changes staged pending human acceptance.
3. Deploy the validated staged version to the configured environment, verify the service and normal workflow, and provide the user with the deployment details and review results. Deployment is part of the default optimization task.
4. Wait for the user's explicit confirmation that human acceptance has passed. If revisions are requested, update, validate, stage, and redeploy the changes for another review.
5. Commit the accepted task changes in both repositories only after that confirmation. Creating or amending commits before human acceptance requires an explicit exception from the user.

- **Testing vs. final Docker acceptance**: Automated tests, benchmarks, profiling, and intermediate validation may use the server's **bare-metal environment** (`$SERVER_COMFYUI_GAUDI` with `.venv`, `./init-hpu.sh`, `./start-hpu.sh`, and `pytest`; stop the Docker service first when sharing an HPU card) for faster iteration. Before final human acceptance, build and verify the **Docker image** (push to internal staging first, then Docker Hub after acceptance) and run final end-to-end validation on the live Docker Compose service (`:8189`), leaving bare-metal stopped (`./stop-hpu.sh`) and Docker Compose running. Ensure **both the bare-metal environment and the Docker environment remain functional** (no bare-metal-only or Docker-only regressions).

Identify a pending deployment using its baseline commit, staged diff or snapshot, and deployed file hashes. Record its status as deployed and awaiting human acceptance. The detailed workflow is in `comfyui-hpu/optimization/MEASUREMENT.md`.

## Repository and server boundaries

All adaptation plans, investigation diaries, failed/successful paths, and benchmark records belong in this repository. Do not put them in ComfyUI-Gaudi or its commit history. The sibling ComfyUI-Gaudi repository should contain only product code, portable scripts and tests.

Private server details (internal IP, SSH target, optional domain, and `<SERVER_HOME>` paths) live strictly in the local gitignored `comfyui-hpu/deployment/gaudi.env` (see template `comfyui-hpu/deployment/gaudi.env.example`). Read `gaudi.env` when connecting to the server, and never commit real IPs, domains, usernames, absolute home paths, tokens, or credentials to tracked files.

Never modify the server's original `<SERVER_HOME>/ComfyUI` (`$SERVER_COMFYUI_ORIG`) directory. Use the independent `<SERVER_HOME>/ComfyUI-Gaudi` (`$SERVER_COMFYUI_GAUDI`) test checkout. Never record tokens or credentials.

For model downloads, first use the server's existing `HF_ENDPOINT` and `HF_TOKEN`. Do not override the endpoint by default. Use the existing shell proxy or an alternate source only when needed and record the observed failure that justified it. Reuse existing model components, especially VAEs, instead of downloading duplicates.
