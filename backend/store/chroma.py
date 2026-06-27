"""
ChromaDB vector store.
- Seeded from data-is-better-together/10k_prompts_ranked (score >= 4) on first run
- Self-learning: confirmed prompts + positive feedback enter the pool
- Negative feedback degrades score; prompts below threshold are pruned
"""

import json
import hashlib
import logging
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

STORE_DIR        = Path(".sentinel_store/chroma")
MODEL_NAME       = "all-MiniLM-L6-v2"
COLLECTION_NAME  = "prompts"
HF_DATASET       = "data-is-better-together/10k_prompts_ranked"
HF_MIN_SCORE     = 4
SEED_LIMIT       = 2000        # max prompts from HF dataset
PRUNE_THRESHOLD  = 0.3         # score below this → remove from pool
TOP_K            = 5


def _prompt_id(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:16]


class PromptStore:
    def __init__(self):
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(STORE_DIR),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
        self._embedder = SentenceTransformer(MODEL_NAME)
        self._maybe_seed()

    def _maybe_seed(self):
        if self._collection.count() > 0:
            return
        logger.info("Seeding ChromaDB from HF dataset %s …", HF_DATASET)
        try:
            from datasets import load_dataset
            ds = load_dataset(HF_DATASET, split="train")

            # inspect first record to find the right fields
            sample = ds[0]
            logger.info("Dataset fields: %s", list(sample.keys()))

            # find prompt field
            prompt_field = next(
                (f for f in ["prompt", "instruction", "input", "text", "question"] if f in sample),
                None
            )
            # prefer avg_rating over quality (quality is a list of dicts)
            rating_field = next(
                (f for f in ["avg_rating", "average_rating", "score", "rank"] if f in sample),
                None
            )

            if not prompt_field:
                logger.warning("Could not find prompt field in dataset, skipping seed")
                return

            logger.info("Using prompt_field=%s rating_field=%s", prompt_field, rating_field)

            def _get_rating(r):
                v = r.get(rating_field) if rating_field else None
                if v is None:
                    return 0.7
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return 0.7

            if rating_field:
                good = [r for r in ds if _get_rating(r) >= HF_MIN_SCORE][:SEED_LIMIT]
            else:
                good = list(ds)[:SEED_LIMIT]

            if not good:
                logger.warning("No prompts found after filtering, taking first %d unfiltered", SEED_LIMIT)
                good = list(ds)[:SEED_LIMIT]

            prompts = [str(r[prompt_field]) for r in good if r.get(prompt_field)]
            scores  = [min(1.0, _get_rating(r) / 5.0) for r in good if r.get(prompt_field)]
            self._batch_add(prompts, scores, source="hf_dataset")
            logger.info("Seeded %d prompts", len(prompts))
        except Exception as e:
            logger.warning("Could not seed from HF dataset: %s", e)

    def _batch_add(self, prompts: list[str], scores: list[float], source: str):
        embeddings = self._embedder.encode(prompts, show_progress_bar=False).tolist()
        ids        = [_prompt_id(p) for p in prompts]
        metadatas  = [
            {"score": s, "source": source, "feedback_pos": 0, "feedback_neg": 0}
            for s in scores
        ]
        # upsert in chunks of 500
        chunk = 500
        for i in range(0, len(prompts), chunk):
            self._collection.upsert(
                ids=ids[i:i+chunk],
                embeddings=embeddings[i:i+chunk],
                documents=prompts[i:i+chunk],
                metadatas=metadatas[i:i+chunk],
            )

    def similar(self, prompt: str, k: int = TOP_K) -> list[dict]:
        """Return top-K similar prompts with metadata."""
        if self._collection.count() == 0:
            return []
        emb = self._embedder.encode([prompt]).tolist()
        res = self._collection.query(
            query_embeddings=emb,
            n_results=min(k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        results = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            results.append({
                "prompt":   doc,
                "score":    meta.get("score", 0.5),
                "source":   meta.get("source", "unknown"),
                "distance": round(float(dist), 4),
            })
        return results

    def add_user_prompt(self, prompt: str, quality_score: float):
        """Add a user-confirmed improved prompt to the pool."""
        pid  = _prompt_id(prompt)
        emb  = self._embedder.encode([prompt]).tolist()
        self._collection.upsert(
            ids=[pid],
            embeddings=emb,
            documents=[prompt],
            metadatas=[{
                "score":        quality_score,
                "source":       "user",
                "feedback_pos": 0,
                "feedback_neg": 0,
            }],
        )

    def feedback(self, prompt: str, positive: bool):
        """Update score based on thumbs up/down feedback."""
        pid = _prompt_id(prompt)
        try:
            res = self._collection.get(ids=[pid], include=["metadatas", "documents", "embeddings"])
            if not res["ids"]:
                return
            meta = res["metadatas"][0]
            if positive:
                meta["feedback_pos"] = meta.get("feedback_pos", 0) + 1
                meta["score"] = min(1.0, meta.get("score", 0.5) + 0.05)
            else:
                meta["feedback_neg"] = meta.get("feedback_neg", 0) + 1
                meta["score"] = max(0.0, meta.get("score", 0.5) - 0.1)

            self._collection.upsert(
                ids=[pid],
                embeddings=res["embeddings"][0],
                documents=res["documents"][0],
                metadatas=[meta],
            )
            # prune if score too low
            if meta["score"] < PRUNE_THRESHOLD and meta.get("source") == "user":
                self._collection.delete(ids=[pid])
        except Exception as e:
            logger.warning("Feedback update failed: %s", e)

    def count(self) -> int:
        return self._collection.count()


# module-level singleton
_store: PromptStore | None = None


def get_store() -> PromptStore:
    global _store
    if _store is None:
        _store = PromptStore()
    return _store