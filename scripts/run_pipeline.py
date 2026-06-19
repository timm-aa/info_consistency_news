#!/usr/bin/env python3
"""Run entity extraction and ECS scoring over the corpus."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis.breakdown import build_error_breakdown, export_results
from src.extract.entities import EntitySet
from src.extract.matcher import EntityMatcher
from src.gazetteer import Gazetteer, default_gazetteer_path
from src.loaders import load_dataset, load_entities_config
from src.score.ecs import compute_ces
from src.score.matching import score_pair


class EntityCache:
    def __init__(self, matcher: EntityMatcher):
        self.matcher = matcher
        self._cache: dict[tuple[str, str, str], EntitySet] = {}

    def get(
        self,
        row: pd.Series,
        field: str,
        origin: str,
        reference: EntitySet | None = None,
    ) -> EntitySet:
        key = (str(row["id"]), field, origin)
        if key not in self._cache:
            use_weak = origin == "text"
            text = row.get(field)
            extracted = self.matcher.extract_from_text(str(text) if pd.notna(text) else "")
            if use_weak:
                extracted = extracted.merge_weak_labels(self.matcher.weak_labels_from_row(row))
            self._cache[key] = extracted
        return self._cache[key]


def _primary_class(row: pd.Series) -> str:
    value = row.get("classes_en") or row.get("classes") or ""
    if pd.isna(value):
        return ""
    text = str(value).strip("{}")
    if "," in text:
        return text.split(",")[0].strip().strip('"')
    return text.strip('"')


def process_article(
    row: pd.Series,
    pair: dict,
    cache: EntityCache,
    config: dict,
) -> dict | None:
    origin = pair.get("source_entity_origin", "text")
    source_field = pair["source_field"]
    target_field = pair["target_field"]

    if not pd.notna(row.get(source_field)) or not pd.notna(row.get(target_field)):
        return None

    source = cache.get(row, source_field, origin)
    target = cache.get(row, target_field, "summary")
    scoring = score_pair(source, target, config=config)
    match = scoring["match"]

    record = {
        "id": row["id"],
        "pair_id": pair["id"],
        "orig_lang": row.get("orig_lang"),
        "primary_class": _primary_class(row),
        "exact_macro_f1": scoring["exact"]["macro_f1"],
        "exact_micro_f1": scoring["exact"]["micro_f1"],
        "generalized_macro_f1": scoring["generalized"]["macro_f1"],
        "generalized_micro_f1": scoring["generalized"]["micro_f1"],
        "ces": compute_ces(match, mode="exact", config=config),
        "ces_generalized": compute_ces(match, mode="generalized", config=config),
        "generalized_count": len(match.generalized_pairs),
    }

    for entity_type in ("geography", "product_fine", "product_coarse", "measure"):
        per_type = scoring["exact"]["per_type"][entity_type]
        record[f"{entity_type}_tp"] = int(per_type["tp"])
        record[f"{entity_type}_fn"] = int(per_type["fn"])
        record[f"{entity_type}_fp"] = int(per_type["fp"])
        record[f"{entity_type}_f1"] = per_type["f1"]

    return record


def _load_processed_keys(scores_path: Path) -> set[tuple[str, str]]:
    if not scores_path.exists():
        return set()
    existing = pd.read_parquet(scores_path)
    return set(zip(existing["id"].astype(str), existing["pair_id"].astype(str)))


def run_pipeline(
    limit: int | None = None,
    clean_only: bool = True,
    resume: bool = True,
) -> pd.DataFrame:
    config = load_entities_config(ROOT)
    gazetteer_path = default_gazetteer_path(ROOT)
    if not gazetteer_path.exists():
        raise FileNotFoundError(
            f"Gazetteer not found at {gazetteer_path}. Run scripts/build_gazetteer.py first."
        )

    df = load_dataset()
    if clean_only and "status" in df.columns:
        df = df[df["status"] == "checked_id"].copy()

    if limit is not None:
        df = df.head(limit).copy()

    matcher = EntityMatcher(Gazetteer.from_file(gazetteer_path))
    cache = EntityCache(matcher)

    output_dir = ROOT / "results"
    scores_path = output_dir / "article_scores.parquet"
    processed = _load_processed_keys(scores_path) if resume else set()

    records: list[dict] = []
    if resume and scores_path.exists():
        records = pd.read_parquet(scores_path).to_dict(orient="records")

    pairs = config["comparison_pairs"]
    total = len(df) * len(pairs)
    done = 0

    for _, row in df.iterrows():
        for pair in pairs:
            key = (str(row["id"]), pair["id"])
            if key in processed:
                done += 1
                continue
            record = process_article(row, pair, cache, config)
            done += 1
            if record is not None:
                records.append(record)
                processed.add(key)
            if done % 5000 == 0:
                print(f"Processed {done:,}/{total:,}")

    scores_df = pd.DataFrame(records)
    breakdown = build_error_breakdown(scores_df)
    export_results(scores_df, breakdown, output_dir)
    return scores_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ECS extraction pipeline")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N rows")
    parser.add_argument(
        "--include-duplicates",
        action="store_true",
        help="Include rows with status=duplicated_id",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute all scores from scratch",
    )
    args = parser.parse_args()

    scores_df = run_pipeline(
        limit=args.limit,
        clean_only=not args.include_duplicates,
        resume=not args.no_resume,
    )
    print(f"Saved scores for {len(scores_df):,} article-pair records")
    print(scores_df.groupby("pair_id")[["exact_macro_f1", "ces"]].mean().round(3))


if __name__ == "__main__":
    main()
