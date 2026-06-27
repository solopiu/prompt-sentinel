# Prompt Sentinel 🛡️

A prompt optimization tool that improves your prompts before sending them to an LLM — with minimal token usage. Most of the intelligence is deterministic or embedding-based. Only one LLM call is made: the final execution.

---

## What it does

You write what you want to achieve. Prompt Sentinel:

1. **Analyzes** your prompt for structural components (goal, context, output format, constraints, specificity)
2. **Finds similar** high-quality prompts from a reference pool using semantic search
3. **Reconstructs** an improved version by injecting missing components
4. **Shows a diff** — you confirm, edit, or reject the changes
5. **Executes** the confirmed prompt against your chosen model (streaming)
6. **Learns** — your 👍/👎 feedback updates the reference pool over time

---

## How it works

### Pipeline

```
[your prompt]
      │
      ▼
┌─────────────────────────────────────────────────┐
│  Step 1 — Deterministic analysis (zero LLM)     │
│  Regex + heuristic checks for 6 components:     │
│   • goal          (weight 0.30)                 │
│   • context       (weight 0.20)                 │
│   • output format (weight 0.20)                 │
│   • constraints   (weight 0.15)                 │
│   • specificity   (weight 0.10)                 │
│   • examples      (weight 0.05)                 │
└─────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────┐
│  Step 2 — Embedding similarity (zero LLM)       │
│  sentence-transformers (all-MiniLM-L6-v2)       │
│  ChromaDB cosine search over reference pool     │
│  Seed: 2000 prompts from HF dataset             │
│        data-is-better-together/10k_prompts_ranked│
│        (filtered score ≥ 4/5)                   │
└─────────────────────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────────────────────┐
│  Step 3 — Reconstruction (zero LLM)             │
│  Injects missing components as structured hints │
│  Uses patterns from top-K similar prompts       │
│  Returns diff for user review                   │
└─────────────────────────────────────────────────┘
      │
      ▼
   [user confirms / edits / rejects]
      │
      ▼
┌─────────────────────────────────────────────────┐
│  Step 4 — Execution (1 LLM call)                │
│  Streaming SSE response                         │
│  OpenAI / Anthropic / OpenRouter                │
└─────────────────────────────────────────────────┘
      │
      ▼
   [user gives 👍 or 👎]
      │
      ▼
┌─────────────────────────────────────────────────┐
│  Step 5 — Self-learning                         │
│  👍 → prompt enters reference pool              │
│  👎 → score decremented; pruned below 0.3       │
│  ChromaDB persisted to disk between runs        │
└─────────────────────────────────────────────────┘
```

### Why this approach

Most "prompt optimizer" tools use an LLM to critique and rewrite your prompt — meaning you spend 2-3x the tokens before even getting an answer. Prompt Sentinel does the analysis and reconstruction without any LLM, so the only token cost is the response you actually wanted.

The reference pool grows smarter over time as users confirm prompts that produce good results, without any fine-tuning or training.

---

## Stack

| Component | Tech |
|---|---|
| Embedding | `sentence-transformers` `all-MiniLM-L6-v2` (local, no API) |
| Vector store | `ChromaDB` (embedded, persisted to `.sentinel_store/`) |
| Seed dataset | `data-is-better-together/10k_prompts_ranked` (HF, loaded once) |
| Backend | `FastAPI` + SSE streaming |
| Frontend | Vanilla React (no build step, single HTML file) |
| LLM providers | OpenAI, Anthropic, OpenRouter (200+ open source models) |
| Runtime | `uv` (deps + lockfile) + `mise` (Python version + tasks) |

---

## Project structure

```
prompt-sentinel/
├── backend/
│   ├── optimizer/
│   │   ├── analyzer.py        # deterministic structural analysis
│   │   └── reconstructor.py   # prompt reconstruction + diff
│   ├── store/
│   │   └── chroma.py          # ChromaDB store + self-learning
│   ├── models/
│   │   └── llm.py             # unified LLM caller
│   └── main.py                # FastAPI: /analyze /improve /execute /feedback
├── frontend/
│   └── index.html             # React UI, mobile-first, no build step
├── pyproject.toml             # uv deps
├── uv.lock                    # lockfile
├── mise.toml                  # tool versions + task runner
├── Dockerfile                 # for HF Spaces / Docker deploy
├── docker-compose.yml         # local Docker dev
└── .env.example
```

---

## Setup

### Prerequisites

```bash
# install mise (manages Python + uv versions)
curl https://mise.run | sh
# then restart your shell or run: source ~/.bashrc
```

### Install

```bash
git clone <repo>
cd prompt-sentinel

mise install          # installs Python 3.11 + uv
mise run install      # uv sync (installs all deps)

cp .env.example .env
# fill in at least one API key
```

### Run

```bash
mise run dev
# → http://localhost:8000
```

On first run, ChromaDB seeds itself from the HF dataset (~2000 prompts, takes ~30s).

### Available tasks

```bash
mise run install   # uv sync
mise run dev       # uvicorn with hot reload (port 8000)
mise run serve     # production server (port 7860)
mise run test      # pytest
```

---

## Docker

```bash
docker-compose up
# → http://localhost:8000
```

---

## Deploy on Hugging Face Spaces

1. Create a new Space → type: **Docker**
2. Push this repo
3. Add your API keys as **Secrets** (not env vars) in the Space settings:
   - `OPENAI_API_KEY`
   - `ANTHROPIC_API_KEY` (optional)
   - `OPENROUTER_API_KEY` (optional, for open source models)
   - use ollama (default), in order to install ollama

      ### instructions
      brew install ollama
      ollama serve
      #### download model
      ollama pull llama3.2        # 2GB
      #### or
      ollama pull mistral         # 4GB
      #### or
      ollama pull phi3            # 2GB
4. The app will be available at `https://huggingface.co/spaces/<your-space>`

Note: HF Spaces resets the filesystem on restart. The ChromaDB store (`.sentinel_store/`) will be lost between restarts unless you add persistent storage. For a persistent deployment, mount an external volume or push the store to HF Datasets.

---

## Supported models

| Model | Provider | Notes |
|---|---|---|
| Any installed model | **Ollama (local)** | Zero cost, no API key — detected automatically |
| GPT-4o mini | OpenAI | Default cloud option |
| GPT-4o | OpenAI | Stronger |
| Claude Haiku | Anthropic | Fast |
| Claude Sonnet 4 | Anthropic | Strong |
| Llama 3.3 70B | OpenRouter | Hosted open source |
| Mistral Small 3.2 | OpenRouter | Hosted open source |
| Gemma 3 27B | OpenRouter | Hosted open source |
| Qwen3 30B | OpenRouter | Hosted open source |

### Using Ollama (local models)

```bash
# install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# pull any model
ollama pull llama3.2
ollama pull mistral
ollama pull phi3

# Prompt Sentinel auto-detects installed models at startup
```

Ollama models appear at the top of the model dropdown under **🖥 Local (Ollama)**. No API key needed. The app talks to `http://localhost:11434` by default — override with `OLLAMA_HOST` in `.env`.

OpenRouter gives access to 200+ hosted open source models with a single API key — useful when you need a larger model than what runs locally.

---

## API

| Endpoint | Method | Description |
|---|---|---|
| `/analyze` | POST | Structural analysis of a prompt (no LLM) |
| `/improve` | POST | Analysis + embedding similarity + reconstruction (no LLM) |
| `/execute` | POST | Run prompt against model, streaming SSE |
| `/feedback` | POST | 👍/👎 update ChromaDB scores |
| `/models` | GET | List available models |
| `/store/count` | GET | Number of prompts in reference pool |

Interactive docs: `http://localhost:8000/docs`

---

## Environment variables

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...   # optional
OPENROUTER_API_KEY=sk-or-...   # optional
OLLAMA_HOST=http://localhost:11434  # optional, default shown
```

API keys can also be passed per-request via the UI (not stored server-side).
Ollama models require no API key — just have Ollama running locally.
