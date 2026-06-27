"""
FastAPI backend.

POST /analyze      — deterministic analysis (no LLM)
POST /improve      — analyze + embedding similarity + reconstruct (no LLM)
POST /execute      — run confirmed prompt against chosen model (1 LLM call)
POST /feedback     — 👍/👎 updates ChromaDB score
GET  /models       — available models list
GET  /store/count  — how many prompts in the store
GET  /             — frontend
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from backend.optimizer.analyzer import analyze
from backend.optimizer.reconstructor import reconstruct, diff
from backend.store.chroma import get_store
from backend.models.llm import call as llm_call, MODELS, list_ollama_models

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Prompt Sentinel")
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_frontend():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"status": "ok"}


# ── Schemas ───────────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    prompt: str

class ImproveRequest(BaseModel):
    prompt: str

class ExecuteRequest(BaseModel):
    prompt: str          # the confirmed (possibly improved) prompt
    model_id: str
    api_keys: dict = {}

class FeedbackRequest(BaseModel):
    prompt: str
    positive: bool
    add_to_pool: bool = False
    quality_score: float = 0.7


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/models")
def get_models():
    return [
        {"id": mid, "label": meta["label"], "provider": meta["provider"]}
        for mid, meta in MODELS.items()
    ]

@app.get("/ollama/models")
def get_ollama_models():
    """Returns locally installed Ollama models. Empty list if Ollama not running."""
    return list_ollama_models()

@app.get("/store/count")
def store_count():
    return {"count": get_store().count()}

@app.get("/store/prompts")
def store_prompts(limit: int = 50):
    """Return saved prompts from the pool, user-contributed ones first."""
    store = get_store()
    if store.count() == 0:
        return []
    try:
        res = store._collection.get(
            where={"source": "user"},
            limit=limit,
            include=["documents", "metadatas"],
        )
        return [
            {"prompt": doc, "score": meta.get("score", 0), "feedback_pos": meta.get("feedback_pos", 0)}
            for doc, meta in zip(res["documents"], res["metadatas"])
        ]
    except Exception:
        return []

@app.post("/analyze")
def analyze_prompt(req: AnalyzeRequest):
    result = analyze(req.prompt)
    return {
        "score":       result.score,
        "present":     result.present,
        "missing":     result.missing,
        "suggestions": result.suggestions,
        "word_count":  result.word_count,
        "char_count":  result.char_count,
    }

@app.post("/improve")
def improve_prompt(req: ImproveRequest):
    analysis = analyze(req.prompt)
    similar  = get_store().similar(req.prompt)
    improved, changes = reconstruct(req.prompt, analysis, similar)
    return {
        "original":    req.prompt,
        "improved":    improved,
        "changes":     changes,
        "diff":        diff(req.prompt, improved),
        "analysis":    {
            "score":       analysis.score,
            "present":     analysis.present,
            "missing":     analysis.missing,
            "suggestions": analysis.suggestions,
        },
        "similar": [
            {"prompt": s["prompt"][:120], "score": s["score"], "distance": s["distance"]}
            for s in similar[:3]
        ],
    }

@app.post("/execute")
async def execute_prompt(req: ExecuteRequest):
    """Stream the LLM response via SSE."""
    async def stream() -> AsyncIterator[dict]:
        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: llm_call(req.model_id, req.prompt, req.api_keys),
            )
            # stream word by word for UX
            words = response.split(" ")
            buf = ""
            for i, word in enumerate(words):
                buf += word + (" " if i < len(words) - 1 else "")
                if len(buf) > 20 or i == len(words) - 1:
                    yield {"data": json.dumps({"type": "token", "text": buf})}
                    buf = ""
                    await asyncio.sleep(0)
            yield {"data": json.dumps({"type": "done", "full": response})}
        except Exception as e:
            yield {"data": json.dumps({"type": "error", "message": str(e)})}

    return EventSourceResponse(stream())

@app.post("/feedback")
def feedback(req: FeedbackRequest):
    store = get_store()
    store.feedback(req.prompt, req.positive)
    if req.add_to_pool and req.positive:
        store.add_user_prompt(req.prompt, req.quality_score)
    return {"ok": True}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)