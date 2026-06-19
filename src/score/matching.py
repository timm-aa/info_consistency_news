"""Entity set matching with exact and generalized modes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.extract.entities import EntitySet
from src.loaders import load_entities_config


@dataclass
class MatchResult:
    exact_matches: dict[str, set[str]] = field(default_factory=dict)
    generalized_pairs: list[tuple[str, str, str]] = field(default_factory=list)
    source_only: dict[str, set[str]] = field(default_factory=dict)
    target_only: dict[str, set[str]] = field(default_factory=dict)

    def tp_by_type(self, entity_type: str) -> int:
        return len(self.exact_matches.get(entity_type, set()))

    def fn_by_type(self, entity_type: str) -> int:
        return len(self.source_only.get(entity_type, set()))

    def fp_by_type(self, entity_type: str) -> int:
        return len(self.target_only.get(entity_type, set()))


def _build_generalization_map(config: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for group, members in config.get("generalized_product_groups", {}).items():
        for member in members:
            mapping[member.lower()] = group
    return mapping


def _generalized_lookup(value: str, mapping: dict[str, str]) -> set[str]:
    normalized = value.lower()
    results = {normalized, value}
    if normalized in mapping:
        results.add(mapping[normalized])
    for member, group in mapping.items():
        if member in normalized or normalized in member:
            results.add(group)
    if value.startswith("ITC "):
        results.add(value)
    return results


def match_entity_sets(
    source: EntitySet,
    target: EntitySet,
    config: dict[str, Any] | None = None,
) -> MatchResult:
    config = config or load_entities_config()
    gen_map = _build_generalization_map(config)
    result = MatchResult()

    for entity_type in source.all_types():
        source_values = source.by_type(entity_type)
        target_values = target.by_type(entity_type)

        exact = source_values & target_values
        result.exact_matches[entity_type] = exact

        matched_source: set[str] = set(exact)
        matched_target: set[str] = set(exact)

        for src in source_values - exact:
            src_general = _generalized_lookup(src, gen_map)
            for tgt in target_values - exact:
                tgt_general = _generalized_lookup(tgt, gen_map)
                if src_general & tgt_general:
                    matched_source.add(src)
                    matched_target.add(tgt)
                    result.generalized_pairs.append((entity_type, src, tgt))
                    break

        result.source_only[entity_type] = source_values - matched_source
        result.target_only[entity_type] = target_values - matched_target

    return result


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def score_from_match(match: MatchResult, mode: str = "exact") -> dict[str, Any]:
    per_type: dict[str, dict[str, float]] = {}
    tps: list[int] = []
    fps: list[int] = []
    fns: list[int] = []

    for entity_type in ("geography", "product_fine", "product_coarse", "measure"):
        if mode == "exact":
            tp = match.tp_by_type(entity_type)
            fp = match.fp_by_type(entity_type)
            fn = match.fn_by_type(entity_type)
        else:
            tp = match.tp_by_type(entity_type) + len(
                [p for p in match.generalized_pairs if p[0] == entity_type]
            )
            fp = max(0, match.fp_by_type(entity_type) - len(
                [p for p in match.generalized_pairs if p[0] == entity_type]
            ))
            fn = max(0, match.fn_by_type(entity_type) - len(
                [p for p in match.generalized_pairs if p[0] == entity_type]
            ))
        metrics = prf(tp, fp, fn)
        per_type[entity_type] = metrics
        if tp + fn > 0:
            tps.append(tp)
            fps.append(fp)
            fns.append(fn)

    macro_f1 = (
        sum(v["f1"] for v in per_type.values()) / len(per_type) if per_type else 0.0
    )
    micro = prf(sum(tps), sum(fps), sum(fns))

    return {
        "per_type": per_type,
        "macro_f1": macro_f1,
        "micro_f1": micro["f1"],
        "micro_precision": micro["precision"],
        "micro_recall": micro["recall"],
    }


def score_pair(source: EntitySet, target: EntitySet, config: dict[str, Any] | None = None) -> dict[str, Any]:
    match = match_entity_sets(source, target, config=config)
    return {
        "match": match,
        "exact": score_from_match(match, mode="exact"),
        "generalized": score_from_match(match, mode="generalized"),
    }
