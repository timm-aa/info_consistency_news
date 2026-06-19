"""Shared helpers for dataset exploratory data analysis."""

from __future__ import annotations

import ast
import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from src.loaders import default_data_path as _default_data_path
from src.loaders import load_dataset as _load_dataset
from src.loaders import project_root as _project_root


def project_root(start: Path | None = None) -> Path:
    return _project_root(start)


def default_data_path(root: Path | None = None) -> Path:
    return _default_data_path(root)


def parse_class_field(value: object) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value).strip()
    if text.startswith("{"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, set):
                return sorted(str(x) for x in parsed)
            if isinstance(parsed, (list, tuple)):
                return [str(x) for x in parsed]
        except (SyntaxError, ValueError):
            pass
    return [text]


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    return _load_dataset(path)


def char_lengths(series: pd.Series) -> pd.Series:
    return series.dropna().astype(str).str.len()


def define_subsets(df: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "main": (
            df["text"].notna()
            & df["summary_ru"].notna()
            & df["summary_en"].notna()
            & df["orig_lang"].notna()
        ),
        "orig_lang_summary": df["text"].notna() & df["summary_orig_lang"].notna(),
        "clean": df["status"].eq("checked_id") if "status" in df.columns else pd.Series(True, index=df.index),
        "duplicate_status": df["status"].eq("duplicated_id") if "status" in df.columns else pd.Series(False, index=df.index),
    }


def compute_eda_stats(df: pd.DataFrame) -> dict[str, Any]:
    subsets = define_subsets(df)

    stats: dict[str, Any] = {
        "total_records": len(df),
        "main_subset": int(subsets["main"].sum()),
        "orig_lang_subset": int(subsets["orig_lang_summary"].sum()),
        "clean_subset": int(subsets["clean"].sum()),
        "duplicate_status_records": int(subsets["duplicate_status"].sum()),
        "duplicate_texts": int(df["text"].duplicated().sum()),
    }

    for col in [
        "text",
        "summary_ru",
        "summary_en",
        "summary_orig_lang",
        "locations",
        "locations_en",
        "product",
        "itc_codes",
        "itc_codes_en",
        "classes",
        "classes_en",
    ]:
        if col in df.columns:
            stats[f"{col}_nonnull"] = int(df[col].notna().sum())
            stats[f"{col}_nonnull_pct"] = round(100 * df[col].notna().mean(), 2)

    for col in ["text", "summary_ru", "summary_en", "summary_orig_lang"]:
        if col not in df.columns:
            continue
        lens = char_lengths(df[col])
        if len(lens) == 0:
            continue
        stats[f"{col}_chars_mean"] = round(float(lens.mean()), 1)
        stats[f"{col}_chars_median"] = round(float(lens.median()), 1)
        stats[f"{col}_chars_p90"] = round(float(lens.quantile(0.9)), 1)

    stats["date_min"] = str(df["dates"].min())
    stats["date_max"] = str(df["dates"].max())
    return stats


def class_counts(df: pd.DataFrame, column: str = "classes", top_n: int = 20) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    for value in df[column].dropna():
        counter.update(parse_class_field(value))
    rows = counter.most_common(top_n)
    return pd.DataFrame(rows, columns=[column, "count"])


def coverage_table(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "text",
        "summary_ru",
        "summary_en",
        "summary_orig_lang",
        "orig_lang",
        "locations",
        "locations_en",
        "product",
        "itc_codes",
        "classes",
        "status",
    ]
    rows = []
    total = len(df)
    for col in columns:
        if col not in df.columns:
            continue
        nonnull = int(df[col].notna().sum())
        rows.append(
            {
                "field": col,
                "non_null": nonnull,
                "missing": total - nonnull,
                "coverage_pct": round(100 * nonnull / total, 2),
            }
        )
    return pd.DataFrame(rows)


def length_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["text", "summary_ru", "summary_en", "summary_orig_lang"]:
        if col not in df.columns:
            continue
        lens = char_lengths(df[col])
        if len(lens) == 0:
            continue
        rows.append(
            {
                "field": col,
                "count": int(len(lens)),
                "mean": round(float(lens.mean()), 1),
                "median": round(float(lens.median()), 1),
                "p90": round(float(lens.quantile(0.9)), 1),
                "min": int(lens.min()),
                "max": int(lens.max()),
            }
        )
    return pd.DataFrame(rows)


def export_eda_report(
    df: pd.DataFrame,
    output_dir: Path | str,
    stats: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = stats or compute_eda_stats(df)
    orig_lang = df["orig_lang"].value_counts(dropna=False)
    status = df["status"].value_counts(dropna=False) if "status" in df.columns else pd.Series(dtype=int)
    classes = class_counts(df, "classes", top_n=20)

    report_lines = [
        "# Dataset EDA Report",
        "",
        f"- Total records: **{stats['total_records']:,}**",
        f"- Main subset: **{stats['main_subset']:,}**",
        f"- Orig-language subset: **{stats['orig_lang_subset']:,}**",
        f"- Clean subset (`checked_id`): **{stats['clean_subset']:,}**",
        f"- Duplicate texts: **{stats['duplicate_texts']:,}**",
        f"- Date range: {stats['date_min']} — {stats['date_max']}",
        "",
        "## Field coverage",
        "",
    ]

    for _, row in coverage_table(df).iterrows():
        report_lines.append(
            f"- `{row['field']}`: {int(row['non_null']):,} ({row['coverage_pct']}%)"
        )

    report_lines.extend(
        [
            "",
            "## Text lengths (characters)",
            "",
        ]
    )
    for _, row in length_summary(df).iterrows():
        report_lines.append(
            f"- `{row['field']}`: mean {row['mean']}, "
            f"median {row['median']}, p90 {row['p90']}"
        )

    report_lines.extend(["", "## Original language distribution", ""])
    for lang, count in orig_lang.items():
        report_lines.append(f"- {lang}: {count:,}")

    if len(status):
        report_lines.extend(["", "## Status", ""])
        for name, count in status.items():
            report_lines.append(f"- {name}: {count:,}")

    report_lines.extend(["", "## Top news classes (RU)", ""])
    for _, row in classes.iterrows():
        report_lines.append(f"- {row['classes']}: {row['count']:,}")

    json_path = output_dir / "eda_stats.json"
    md_path = output_dir / "eda_report.md"
    json_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return json_path, md_path
