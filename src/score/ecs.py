"""Critical Entity Score (CES) and related metrics."""

from __future__ import annotations

from typing import Any

from src.loaders import load_entities_config
from src.score.matching import MatchResult, prf


def compute_ces(match: MatchResult, mode: str = "exact", config: dict[str, Any] | None = None) -> float:
    config = config or load_entities_config()
    weights = config.get("weights", {})

    weighted_recall_num = 0.0
    weighted_recall_den = 0.0

    for entity_type, weight in weights.items():
        if mode == "exact":
            tp = match.tp_by_type(entity_type)
            fn = match.fn_by_type(entity_type)
        else:
            generalized = len([p for p in match.generalized_pairs if p[0] == entity_type])
            tp = match.tp_by_type(entity_type) + generalized
            fn = max(0, match.fn_by_type(entity_type) - generalized)

        source_total = tp + fn
        if source_total == 0:
            continue
        weighted_recall_num += weight * tp
        weighted_recall_den += weight * source_total

    if weighted_recall_den == 0:
        return 1.0
    return weighted_recall_num / weighted_recall_den
