"""Unified LLM caller. Returns plain string."""

import os
import httpx
from openai import OpenAI
import anthropic

OPENROUTER_BASE = "https://openrouter.ai/api/v1"

def _ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# Static cloud models
MODELS = {
    "gpt-4o-mini":   {"provider": "openai",      "label": "GPT-4o mini"},
    "gpt-4o":        {"provider": "openai",       "label": "GPT-4o"},
    "claude-haiku-4-5-20251001": {"provider": "anthropic", "label": "Claude Haiku"},
    "claude-sonnet-4-20250514":  {"provider": "anthropic", "label": "Claude Sonnet 4"},
    "meta-llama/llama-3.3-70b-instruct":        {"provider": "openrouter", "label": "Llama 3.3 70B"},
    "mistralai/mistral-small-3.2-24b-instruct": {"provider": "openrouter", "label": "Mistral Small 3.2"},
    "google/gemma-3-27b-it":                    {"provider": "openrouter", "label": "Gemma 3 27B"},
    "qwen/qwen3-30b-a3b":                       {"provider": "openrouter", "label": "Qwen3 30B"},
}


def list_ollama_models() -> list[dict]:
    """Returns installed Ollama models, empty list if Ollama unreachable."""
    try:
        r = httpx.get(f"{_ollama_host()}/api/tags", timeout=3)
        r.raise_for_status()
        return [
            {"id": f"ollama:{m['name']}", "label": m["name"], "provider": "ollama"}
            for m in r.json().get("models", [])
        ]
    except Exception:
        return []


def call(model_id: str, prompt: str, api_keys: dict, system: str = "") -> str:
    # Ollama: model_id is "ollama:<name>"
    if model_id.startswith("ollama:"):
        name = model_id[len("ollama:"):]
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        r = httpx.post(
            f"{_ollama_host()}/api/chat",
            json={"model": name, "messages": messages, "stream": False},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]

    meta = MODELS.get(model_id)
    if not meta:
        raise ValueError(f"Unknown model: {model_id}")
    provider = meta["provider"]

    if provider == "openai":
        client = OpenAI(api_key=api_keys.get("openai") or os.environ.get("OPENAI_API_KEY"))
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(model=model_id, messages=messages)
        return resp.choices[0].message.content

    if provider == "anthropic":
        client = anthropic.Anthropic(api_key=api_keys.get("anthropic") or os.environ.get("ANTHROPIC_API_KEY"))
        resp = client.messages.create(
            model=model_id, max_tokens=2048,
            system=system or "You are a helpful assistant.",
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text

    if provider == "openrouter":
        client = OpenAI(
            api_key=api_keys.get("openrouter") or os.environ.get("OPENROUTER_API_KEY"),
            base_url=OPENROUTER_BASE,
        )
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = client.chat.completions.create(model=model_id, messages=messages)
        return resp.choices[0].message.content

    raise ValueError(f"Unknown provider: {provider}")
