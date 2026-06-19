"""Rule-based measure extraction."""

from __future__ import annotations

import re
from typing import Any

from src.extract.entities import Entity, EntitySet
from src.loaders import load_measures_config


class MeasureExtractor:
    def __init__(self, config: dict[str, Any] | None = None):
        config = config or load_measures_config()
        self.patterns: list[tuple[str, re.Pattern[str]]] = []
        for canonical, pattern_list in config.get("patterns", {}).items():
            for pattern in pattern_list:
                self.patterns.append(
                    (canonical, re.compile(pattern, re.IGNORECASE | re.UNICODE))
                )
        self.patterns.sort(key=lambda item: len(item[1].pattern), reverse=True)

    def extract(self, text: str) -> EntitySet:
        entity_set = EntitySet()
        if not text:
            return entity_set

        seen: set[str] = set()
        seen_spans: list[tuple[int, int]] = []

        for canonical, pattern in self.patterns:
            for match in pattern.finditer(text):
                if canonical in seen:
                    continue
                span = match.span()
                if any(not (span[1] <= start or span[0] >= end) for start, end in seen_spans):
                    continue
                seen.add(canonical)
                seen_spans.append(span)
                surface = match.group(0)
                start = max(0, span[0] - 40)
                end = min(len(text), span[1] + 40)
                evidence = text[start:end].replace("\n", " ")
                entity_set.add(
                    Entity(
                        canonical=canonical,
                        entity_type="measure",
                        surface=surface,
                        evidence=evidence,
                    )
                )
        return entity_set
