from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import pandas as pd


def resolve_project_root(
    start_dir: Optional[str] = None,
    markers: Sequence[str] = ('.git', 'pyproject.toml', 'README.md', 'data'),
) -> Path:
    '''
    Resolve the project root directory by walking up from a start directory
    until one of the markers is found.
    '''
    start = Path(start_dir).resolve() if start_dir else Path.cwd().resolve()

    for p in [start, *start.parents]:
        for m in markers:
            if (p / m).exists():
                return p

    return start

def resolve_dataset_path(
    dataset_id_or_path: str,
    base_dir: str = 'data/public',
    parquet_name: str = 'dataset.parquet',
    csv_name: str = 'dataset.csv',
    project_root: Optional[str] = None,
) -> Path:
    '''
    Resolve a dataset identifier or direct path into a concrete file path.

    Resolution order:
    1. If dataset_id_or_path is an existing file path, return it.
    2. Otherwise treat it as dataset_id under base_dir:
       prefer parquet, fallback to csv.

    If base_dir is a relative path, it is resolved relative to the project root.
    '''
    p = Path(dataset_id_or_path)

    if p.exists() and p.is_file():
        return p

    root = resolve_project_root(project_root)
    base_dir_path = Path(base_dir)

    if not base_dir_path.is_absolute():
        base_dir_path = root / base_dir_path

    base = base_dir_path / dataset_id_or_path

    parquet_path = base / parquet_name
    if parquet_path.exists() and parquet_path.is_file():
        return parquet_path

    csv_path = base / csv_name
    if csv_path.exists() and csv_path.is_file():
        return csv_path

    raise FileNotFoundError(
        f'could not resolve dataset. tried: '
        f'file={str(p)}, parquet={str(parquet_path)}, csv={str(csv_path)}'
    )


def load_public_dataset(
    dataset_id_or_path: str,
    base_dir: str = 'data/public',
    required_columns: Optional[Sequence[str]] = None,
    parquet_name: str = 'dataset.parquet',
    csv_name: str = 'dataset.csv',
    project_root: Optional[str] = None,
) -> pd.DataFrame:
    '''
    Load a public dataset (CSV or Parquet) using a standard path convention.

    Expected dataset layout (relative to project root):
    data/public/
      <dataset_id>/
        dataset.parquet or dataset.csv
    '''
    path = resolve_dataset_path(
        dataset_id_or_path=dataset_id_or_path,
        base_dir=base_dir,
        parquet_name=parquet_name,
        csv_name=csv_name,
        project_root=project_root,
    )

    suffix = path.suffix.lower()

    if suffix == '.parquet':
        df = pd.read_parquet(path)
    elif suffix == '.csv':
        df = pd.read_csv(path)
    else:
        raise ValueError(f'unsupported dataset file type: {path.suffix}')

    if required_columns:
        missing = set(required_columns).difference(df.columns)
        if missing:
            raise ValueError(f'missing required columns in dataset: {sorted(missing)}')

    return df
