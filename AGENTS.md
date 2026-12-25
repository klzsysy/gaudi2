# Gaudi2 Repository Rules

- Never commit real internal IPs, domains, usernames, absolute `<SERVER_HOME>` paths, tokens, or credentials to tracked files; keep private server details in local gitignored env files (e.g. `comfyui-hpu/deployment/gaudi.env`).
- For model downloads on the server, use its existing `HF_ENDPOINT` and `HF_TOKEN` by default and reuse existing model components rather than duplicating downloads.
- For ComfyUI / `comfyui-hpu` adaptation or optimization tasks, follow `.agents/rules/comfyui-gaudi.md`.
