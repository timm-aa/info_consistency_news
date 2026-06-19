"""Gazetteer-based entity extraction from text fields."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.extract.entities import Entity, EntitySet
from src.extract.measures import MeasureExtractor
from src.gazetteer import Gazetteer, _split_csv_field, _split_itc_field


class EntityMatcher:
    def __init__(
        self,
        gazetteer: Gazetteer,
        measure_extractor: MeasureExtractor | None = None,
        use_weak_labels: bool = True,
    ):
        self.gazetteer = gazetteer
        self.measure_extractor = measure_extractor or MeasureExtractor()
        self.use_weak_labels = use_weak_labels

    def extract_from_text(self, text: str) -> EntitySet:
        entity_set = EntitySet()
        if not text or not str(text).strip():
            return entity_set

        text = str(text)
        for entity_type in ("geography", "product_fine", "product_coarse"):
            for canonical, surface, evidence in self.gazetteer.find_matches(text, entity_type):
                entity_set.add(
                    Entity(
                        canonical=canonical,
                        entity_type=entity_type,
                        surface=surface,
                        evidence=evidence,
                    )
                )

        entity_set = entity_set.merge_weak_labels(self.measure_extractor.extract(text))
        return entity_set

    def weak_labels_from_row(self, row: pd.Series) -> EntitySet:
        entity_set = EntitySet()
        if not self.use_weak_labels:
            return entity_set

        for token in _split_csv_field(row.get("locations")) + _split_csv_field(
            row.get("locations_en")
        ):
            entity_set.add(
                Entity(canonical=token, entity_type="geography", surface=token, evidence="weak:locations")
            )

        for token in _split_csv_field(row.get("product")):
            entity_set.add(
                Entity(
                    canonical=token.lower(),
                    entity_type="product_fine",
                    surface=token,
                    evidence="weak:product",
                )
            )

        for column in ("itc_codes", "itc_codes_en"):
            for code, label in _split_itc_field(row.get(column)):
                canonical = f"ITC {code}"
                entity_set.add(
                    Entity(
                        canonical=canonical,
                        entity_type="product_coarse",
                        surface=label,
                        evidence=f"weak:{column}",
                    )
                )
        return entity_set

    def extract_field(
        self,
        row: pd.Series,
        field: str,
        origin: str = "text",
    ) -> EntitySet:
        text = row.get(field)
        extracted = self.extract_from_text(str(text) if pd.notna(text) else "")

        if origin == "text" and self.use_weak_labels:
            extracted = extracted.merge_weak_labels(self.weak_labels_from_row(row))

        return extracted
