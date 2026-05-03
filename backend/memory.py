"""
Memory module — JSON-backed short-term and long-term agent memory.
Stores document features and successful plans for future recall.
Schema: image_hash -> {doc_type, plan, features, success_score, timestamp, corrected}
"""

import json
import hashlib
from pathlib import Path
from datetime import datetime

MEMORY_PATH = Path(__file__).parent.parent / "data" / "memory.json"
STATS_PATH = Path(__file__).parent.parent / "data" / "memory_stats.json"


def _load_stats() -> dict:
    if STATS_PATH.exists():
        try:
            return json.loads(STATS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_stats(data: dict) -> None:
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _bump_stat(key: str, by: int = 1) -> None:
    stats = _load_stats()
    stats[key] = int(stats.get(key, 0)) + by
    _save_stats(stats)


def _load() -> dict:
    if MEMORY_PATH.exists():
        with open(MEMORY_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save(data: dict):
    MEMORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(MEMORY_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def image_hash(image_path: str) -> str:
    """Compute SHA-256 hash of image file for deduplication."""
    h = hashlib.sha256()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def recall_similar(features: dict) -> dict | None:
    """Find the most similar past document by doc_type and features.

    Args:
        features: {doc_type, has_equations, has_tables, has_diagrams, estimated_difficulty}

    Returns:
        The best matching memory entry, or None if no match found.
    """
    memory = _load()
    if not memory:
        return None

    best_match = None
    best_score = 0

    for entry_hash, entry in memory.items():
        score = 0
        entry_features = entry.get("features", {})

        # doc_type match is worth the most
        if entry_features.get("doc_type") == features.get("doc_type"):
            score += 3

        # Feature matches
        for key in ["has_equations", "has_tables", "has_diagrams", "has_multiple_columns"]:
            if entry_features.get(key) == features.get(key):
                score += 1

        # Difficulty match
        if entry_features.get("estimated_difficulty") == features.get("estimated_difficulty"):
            score += 1

        # Prefer higher success scores
        score += entry.get("success_score", 0) * 0.5

        if score > best_score:
            best_score = score
            best_match = entry

    # Require minimum similarity threshold
    if best_score >= 4:
        # Sustainability: every recall hit avoids one fresh GPT-4o "decide"
        # call against an unseen-style document, since we reuse the prior plan.
        _bump_stat("recall_hits")
        return best_match

    return None


def record(
    img_hash: str,
    features: dict,
    plan: list[str],
    success_score: float,
    corrected: bool = False,
):
    """Record a completed run to memory.

    Args:
        img_hash: Image hash (never the raw image).
        features: Document features from analysis.
        plan: List of preprocessing steps used.
        success_score: 0.0-1.0 score (OCR confidence, penalized by corrections).
        corrected: Whether the user made manual corrections.
    """
    memory = _load()

    memory[img_hash] = {
        "features": {
            "doc_type": features.get("doc_type"),
            "has_equations": features.get("has_equations", False),
            "has_tables": features.get("has_tables", False),
            "has_diagrams": features.get("has_diagrams", False),
            "has_multiple_columns": features.get("has_multiple_columns", False),
            "estimated_difficulty": features.get("estimated_difficulty", "medium"),
        },
        "plan": plan,
        "success_score": round(success_score, 3),
        "corrected": corrected,
        "timestamp": datetime.now().isoformat(),
    }

    _save(memory)


def get_stats() -> dict:
    """Return memory statistics for display."""
    memory = _load()
    stats = _load_stats()
    return {
        "total_entries": len(memory),
        "doc_types": list(set(
            e.get("features", {}).get("doc_type", "unknown") for e in memory.values()
        )),
        "avg_success_score": (
            round(sum(e.get("success_score", 0) for e in memory.values()) / len(memory), 3)
            if memory else 0
        ),
        "corrections": sum(1 for e in memory.values() if e.get("corrected")),
        "recall_hits": int(stats.get("recall_hits", 0)),
    }
