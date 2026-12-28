# The TimeCopilot site

| Folder | Where it runs | What it does |
|---|---|---|
| `web/site` | Render, free plan | password, form, results; computes nothing |
| `web/space` | Hugging Face Space, ZeroGPU | installs the package from this repository and runs the analyses |

A visitor asks a question (with a CSV, or about values, a link or a Yahoo
Finance symbol named in the question) or writes one call to TimeCopilot. That
call is parsed, never executed: see `space/code_line.py`.

The site is a launcher: it finds the data, calls the package with its default
models and settings, and shows what it returns. The agent adds machine learning,
neural and foundation models by itself, on the CPU of the Space, within the time
budget of the package (7 minutes).

## Set-up, once

1. **Hugging Face**: [create a Space](https://huggingface.co/new-space), SDK
   Gradio, hardware ZeroGPU, private. In its settings, add the secret
   `SITE_PASSWORD`: the password of the site, long, used nowhere else.
2. **Hugging Face**: create two fine-grained
   [tokens](https://huggingface.co/settings/tokens) limited to this Space, one
   that can write (for GitHub), one that can only read (for Render).
3. **GitHub**, Settings > Secrets and variables > Actions: the variable
   `HF_SPACE` (`user/name`) and the secret `HF_TOKEN` (the write token).
4. **GitHub**, Actions > Hugging Face Space > Run workflow (or push to main).
   The first build of the Space installs about 10 GB.
5. **Render**: New > Blueprint, this repository. Give `SITE_PASSWORD` (the same
   as in the Space), `HF_SPACE` and `HF_TOKEN` (the read token).

Optional, on Render: `LLM_API_KEY`, `LLM_PROVIDER` and `LLM_MODEL`, used when a
visitor gives no key. Whoever has the password then spends that key.

Afterwards, a push to main that touches `timecopilot/`, `pyproject.toml` or
`web/` updates the side concerned by itself.

## Limits

- The GPU time of every visitor is counted on the account of the Render token.
  Only the foundation models ticked in the form use it.
- One analysis at a time; the others wait. Results stay two hours in memory and
  are lost when a side restarts.
- Both sides sleep when unused: the first analysis of the day takes longer.

## On your machine

```bash
cd web/space && SITE_PASSWORD=test python app.py
cd web/site && SITE_PASSWORD=test HF_SPACE=http://127.0.0.1:7860 uvicorn main:app
```
