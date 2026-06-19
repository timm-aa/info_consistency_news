"""Build and load gazetteers for geography and product extraction."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.loaders import load_entities_config, project_root


def _split_csv_field(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _split_itc_field(value: object) -> list[tuple[str, str]]:
    if pd.isna(value):
        return []
    parts = []
    for chunk in str(value).split(";;"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if " - " in chunk:
            code, label = chunk.split(" - ", 1)
            parts.append((code.strip(), label.strip()))
        else:
            parts.append((chunk.strip(), chunk.strip()))
    return parts


def _normalize_token(token: str) -> str:
    return re.sub(r"\s+", " ", token.strip())


def _title_canonical(token: str) -> str:
    token = _normalize_token(token)
    if not token:
        return token
    if token.isupper() and len(token) <= 4:
        return token
    return token[:1].upper() + token[1:]


def build_geography_gazetteer(df: pd.DataFrame, manual: dict[str, list[str]]) -> dict[str, list[str]]:
    pair_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for _, row in df.iterrows():
        ru_tokens = _split_csv_field(row.get("locations"))
        en_tokens = _split_csv_field(row.get("locations_en"))
        if ru_tokens and en_tokens and len(ru_tokens) == len(en_tokens):
            for ru, en in zip(ru_tokens, en_tokens):
                canonical = _title_canonical(en)
                pair_counts[canonical][_normalize_token(ru)] += 1
                pair_counts[canonical][_normalize_token(en)] += 1
        else:
            for token in ru_tokens:
                canonical = _title_canonical(token)
                pair_counts[canonical][_normalize_token(token)] += 1
            for token in en_tokens:
                canonical = _title_canonical(token)
                pair_counts[canonical][_normalize_token(token)] += 1

    for canonical, aliases in manual.items():
        bucket = pair_counts.setdefault(canonical, Counter())
        bucket[_normalize_token(canonical)] += 1
        for alias in aliases:
            bucket[_normalize_token(alias)] += 1

    gazetteer: dict[str, list[str]] = {}
    for canonical, counter in pair_counts.items():
        aliases = sorted(counter.keys(), key=len, reverse=True)
        gazetteer[canonical] = aliases
    return gazetteer


def build_product_fine_gazetteer(
    df: pd.DataFrame,
    min_count: int = 5,
    max_entries: int = 2500,
) -> dict[str, list[str]]:
    counter: Counter[str] = Counter()
    for value in df["product"].dropna():
        for token in _split_csv_field(value):
            token = _normalize_token(token)
            if len(token) < 3:
                continue
            if token.upper() in {"CLASSIFIED_BY_TEXT"}:
                continue
            counter[token.lower()] += 1

    gazetteer: dict[str, list[str]] = {}
    for token, count in counter.most_common(max_entries):
        if count < min_count:
            break
        canonical = token.lower()
        aliases = {token, token.lower(), token.capitalize()}
        if token.isascii():
            aliases.add(token.upper())
        gazetteer[canonical] = sorted(aliases, key=len, reverse=True)
    return gazetteer


def build_product_coarse_gazetteer(df: pd.DataFrame) -> dict[str, list[str]]:
    code_labels: dict[str, set[str]] = defaultdict(set)

    for column in ("itc_codes", "itc_codes_en"):
        if column not in df.columns:
            continue
        for value in df[column].dropna():
            for code, label in _split_itc_field(value):
                canonical = f"ITC {code}"
                code_labels[canonical].add(label)
                code_labels[canonical].add(f"{code} - {label}")
                code_labels[canonical].add(code)

    gazetteer: dict[str, list[str]] = {}
    for canonical, labels in code_labels.items():
        aliases = sorted(labels, key=len, reverse=True)
        gazetteer[canonical] = aliases
    return gazetteer


def build_gazetteer(df: pd.DataFrame, config: dict[str, Any] | None = None) -> dict[str, dict[str, list[str]]]:
    config = config or load_entities_config()
    manual_geo = config.get("manual_geography", {})
    return {
        "geography": build_geography_gazetteer(df, manual_geo),
        "product_fine": build_product_fine_gazetteer(df),
        "product_coarse": build_product_coarse_gazetteer(df),
    }


class Gazetteer:
    def __init__(self, data: dict[str, dict[str, list[str]]]):
        self.data = data
        self._compiled: dict[str, list[tuple[str, re.Pattern[str]]]] = {}

    @classmethod
    def from_file(cls, path: Path | str) -> Gazetteer:
        path = Path(path)
        with open(path, encoding="utf-8") as handle:
            return cls(json.load(handle))

    @classmethod
    def from_dataset(cls, df: pd.DataFrame, config: dict[str, Any] | None = None) -> Gazetteer:
        return cls(build_gazetteer(df, config))

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.data, handle, ensure_ascii=False, indent=2)

    def _compile_type(self, entity_type: str) -> list[tuple[str, re.Pattern[str]]]:
        if entity_type in self._compiled:
            return self._compiled[entity_type]

        compiled: list[tuple[str, re.Pattern[str]]] = []
        for canonical, aliases in self.data.get(entity_type, {}).items():
            for alias in sorted(set(aliases), key=len, reverse=True):
                if not alias:
                    continue
                pattern = re.compile(
                    rf"(?<!\w){re.escape(alias)}(?!\w)",
                    re.IGNORECASE if alias.isascii() else 0,
                )
                compiled.append((canonical, pattern))
        self._compiled[entity_type] = compiled
        return compiled

    def find_matches(self, text: str, entity_type: str) -> list[tuple[str, str, str]]:
        if not text:
            return []
        if entity_type == "product_fine":
            return self._find_product_matches(text)
        return self._find_regex_matches(text, entity_type)

    def _find_product_matches(self, text: str) -> list[tuple[str, str, str]]:
        text_lower = text.lower()
        matches: list[tuple[str, str, str]] = []
        seen_canonical: set[str] = set()

        for canonical, aliases in self.data.get("product_fine", {}).items():
            if canonical in seen_canonical:
                continue
            for alias in sorted(set(aliases), key=len, reverse=True):
                alias_lower = alias.lower()
                if len(alias_lower) < 3:
                    continue
                idx = text_lower.find(alias_lower)
                if idx == -1:
                    continue
                before = text_lower[idx - 1] if idx > 0 else " "
                after_idx = idx + len(alias_lower)
                after = text_lower[after_idx] if after_idx < len(text_lower) else " "
                if before.isalnum() or after.isalnum():
                    continue
                surface = text[idx : idx + len(alias)]
                start = max(0, idx - 40)
                end = min(len(text), idx + len(alias) + 40)
                evidence = text[start:end].replace("\n", " ")
                matches.append((canonical, surface, evidence))
                seen_canonical.add(canonical)
                break
        return matches

    def _find_regex_matches(self, text: str, entity_type: str) -> list[tuple[str, str, str]]:
        matches: list[tuple[str, str, str]] = []
        seen_spans: list[tuple[int, int]] = []

        for canonical, pattern in self._compile_type(entity_type):
            for match in pattern.finditer(text):
                span = match.span()
                if any(not (span[1] <= start or span[0] >= end) for start, end in seen_spans):
                    continue
                seen_spans.append(span)
                surface = match.group(0)
                start = max(0, span[0] - 40)
                end = min(len(text), span[1] + 40)
                evidence = text[start:end].replace("\n", " ")
                matches.append((canonical, surface, evidence))
        return matches


def default_gazetteer_path(root: Path | None = None) -> Path:
    root = root or project_root()
    return root / "data" / "gazetteer.json"
