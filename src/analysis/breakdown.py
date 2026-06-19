"""Aggregate pipeline outputs for analysis notebooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def aggregate_by_language(scores_df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        scores_df.groupby(["orig_lang", "pair_id"], observed=True)
        .agg(
            count=("id", "count"),
            exact_macro_f1=("exact_macro_f1", "mean"),
            generalized_macro_f1=("generalized_macro_f1", "mean"),
            ces=("ces", "mean"),
        )
        .reset_index()
    )
    return grouped


def aggregate_by_class(scores_df: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    class_counts = scores_df.groupby("primary_class")["id"].count()
    top_classes = class_counts.nlargest(top_n).index
    subset = scores_df[scores_df["primary_class"].isin(top_classes)]
    grouped = (
        subset.groupby(["primary_class", "pair_id"], observed=True)
        .agg(
            count=("id", "count"),
            exact_macro_f1=("exact_macro_f1", "mean"),
            ces=("ces", "mean"),
        )
        .reset_index()
    )
    return grouped


def error_by_language_entity(scores_df: pd.DataFrame) -> pd.DataFrame:
    entity_types = ["geography", "product_fine", "product_coarse", "measure"]
    rows: list[dict[str, Any]] = []

    for (orig_lang, pair_id), group in scores_df.groupby(["orig_lang", "pair_id"], observed=True):
        for entity_type in entity_types:
            tp = group[f"{entity_type}_tp"].sum()
            fn = group[f"{entity_type}_fn"].sum()
            fp = group[f"{entity_type}_fp"].sum()
            source_total = tp + fn
            rows.append(
                {
                    "orig_lang": orig_lang,
                    "pair_id": pair_id,
                    "entity_type": entity_type,
                    "tp": int(tp),
                    "fn": int(fn),
                    "fp": int(fp),
                    "count": len(group),
                    "loss_rate": fn / source_total if source_total else 0.0,
                    "hallucination_rate": fp / (tp + fp) if (tp + fp) else 0.0,
                }
            )
    return pd.DataFrame(rows)


def error_by_class_entity(scores_df: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    entity_types = ["geography", "product_fine", "product_coarse", "measure"]
    class_counts = scores_df.groupby("primary_class")["id"].count()
    top_classes = class_counts.nlargest(top_n).index
    subset = scores_df[scores_df["primary_class"].isin(top_classes)]
    rows: list[dict[str, Any]] = []

    for (primary_class, pair_id), group in subset.groupby(["primary_class", "pair_id"], observed=True):
        for entity_type in entity_types:
            tp = group[f"{entity_type}_tp"].sum()
            fn = group[f"{entity_type}_fn"].sum()
            fp = group[f"{entity_type}_fp"].sum()
            source_total = tp + fn
            rows.append(
                {
                    "primary_class": primary_class,
                    "pair_id": pair_id,
                    "entity_type": entity_type,
                    "tp": int(tp),
                    "fn": int(fn),
                    "fp": int(fp),
                    "count": len(group),
                    "loss_rate": fn / source_total if source_total else 0.0,
                }
            )
    return pd.DataFrame(rows)


def build_error_breakdown(scores_df: pd.DataFrame) -> dict[str, Any]:
    entity_types = ["geography", "product_fine", "product_coarse", "measure"]
    by_entity_type = {}
    for entity_type in entity_types:
        tp = int(scores_df[f"{entity_type}_tp"].sum())
        fn = int(scores_df[f"{entity_type}_fn"].sum())
        fp = int(scores_df[f"{entity_type}_fp"].sum())
        by_entity_type[entity_type] = {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "loss_rate": fn / (tp + fn) if (tp + fn) else 0.0,
            "hallucination_rate": fp / (tp + fp) if (tp + fp) else 0.0,
        }

    by_pair = (
        scores_df.groupby("pair_id", observed=True)[
            ["exact_macro_f1", "generalized_macro_f1", "ces", "generalized_count"]
        ]
        .mean()
        .round(4)
        .to_dict(orient="index")
    )

    return {
        "by_entity_type": by_entity_type,
        "by_pair": by_pair,
        "total_records": int(len(scores_df)),
    }


def export_results(
    scores_df: pd.DataFrame,
    breakdown: dict[str, Any],
    output_dir: Path | str,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scores_df.to_parquet(output_dir / "article_scores.parquet", index=False)
    scores_df.to_csv(output_dir / "article_scores.csv", index=False)
    aggregate_by_language(scores_df).to_csv(output_dir / "ecs_by_language.csv", index=False)
    aggregate_by_class(scores_df).to_csv(output_dir / "ecs_by_class.csv", index=False)
    error_by_language_entity(scores_df).to_csv(
        output_dir / "error_by_language_entity.csv", index=False
    )
    error_by_class_entity(scores_df).to_csv(
        output_dir / "error_by_class_entity.csv", index=False
    )

    with open(output_dir / "error_breakdown.json", "w", encoding="utf-8") as handle:
        json.dump(breakdown, handle, ensure_ascii=False, indent=2)

    pair_summary = (
        scores_df.groupby("pair_id", observed=True)[
            [
                "exact_macro_f1",
                "generalized_macro_f1",
                "ces",
                "ces_generalized",
                "generalized_count",
            ]
        ]
        .mean()
        .round(4)
        .reset_index()
    )
    pair_summary.to_csv(output_dir / "ecs_by_pair.csv", index=False)
