#!/usr/bin/env python3
"""Build gazetteer JSON from the dataset."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gazetteer import Gazetteer, default_gazetteer_path
from src.loaders import load_dataset


def main() -> None:
    df = load_dataset()
    gazetteer = Gazetteer.from_dataset(df)
    output_path = default_gazetteer_path(ROOT)
    gazetteer.save(output_path)

    for entity_type, entries in gazetteer.data.items():
        print(f"{entity_type}: {len(entries):,} canonical entries")

    print(f"Saved gazetteer to {output_path}")


if __name__ == "__main__":
    main()
