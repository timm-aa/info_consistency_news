#!/usr/bin/env python3
"""CLI entry point for dataset EDA export."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eda_utils import compute_eda_stats, export_eda_report, load_dataset
OUTPUT_DIR = ROOT / "results"


def main() -> None:
    df = load_dataset()
    stats = compute_eda_stats(df)
    json_path, md_path = export_eda_report(df, OUTPUT_DIR, stats=stats)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
