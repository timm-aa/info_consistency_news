"""Project path and configuration loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

DATASET_RELATIVE_PATH = Path("data") / "raw" / "dataset.xlsx"


def project_root(start: Path | None = None) -> Path:
    if start is None:
        start = Path.cwd()
    start = start.resolve()
    for candidate in (start, *start.parents):
        if (candidate / DATASET_RELATIVE_PATH).exists():
            return candidate
        if (candidate / "configs" / "entities.yaml").exists():
            return candidate
    return start


def load_yaml(path: Path | str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_entities_config(root: Path | None = None) -> dict[str, Any]:
    root = root or project_root()
    return load_yaml(root / "configs" / "entities.yaml")


def load_measures_config(root: Path | None = None) -> dict[str, Any]:
    root = root or project_root()
    return load_yaml(root / "configs" / "measures.yaml")


def default_data_path(root: Path | None = None) -> Path:
    root = root or project_root()
    return root / DATASET_RELATIVE_PATH


def load_dataset(path: Path | str | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else default_data_path()
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Expected file: {DATASET_RELATIVE_PATH}"
        )
    df = pd.read_excel(path)
    if "summary_orig_lang " in df.columns:
        df = df.rename(columns={"summary_orig_lang ": "summary_orig_lang"})
    df["dates"] = pd.to_datetime(df["dates"], errors="coerce")
    return df
