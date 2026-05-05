#!/usr/bin/env python3
"""
Export MLflow experiments/runs (metrics/params/tags) to CSV.

Works well with RapidFire AI's bundled MLflow server started via `rapidfireai start`.

Default tracking URI: http://127.0.0.1:8852

Examples:
  python3 ~/export.py
  python3 ~/export.py --tracking-uri http://127.0.0.1:8852 --out-dir ~/mlflow_exports
  python3 ~/export.py --experiment-name exp5-rag-pipeline-search-k-reranker_5
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional

try:
    import mlflow  # type: ignore
except ModuleNotFoundError as e:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: mlflow\n"
        "\n"
        "Install it in the environment you run this script with, e.g.:\n"
        "  pip install mlflow pandas\n"
        "\n"
        "If you're using your course conda env, make sure it's activated first:\n"
        "  conda activate cse234\n"
        "  python3 ~/export.py\n"
    ) from e

try:
    import pandas as pd  # type: ignore
except ModuleNotFoundError as e:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: pandas\n"
        "\n"
        "Install it in the environment you run this script with, e.g.:\n"
        "  pip install pandas\n"
    ) from e


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_UTC")


def _safe_name(name: str) -> str:
    name = name.strip() or "unnamed"
    # Keep it readable but filesystem-safe.
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def _ensure_out_dir(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    # Avoid Excel formula injection if someone opens the CSV.
    df = df.copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].map(lambda x: f"'{x}" if isinstance(x, str) and x[:1] in ("=", "+", "-", "@") else x)
    df.to_csv(path, index=False)


def _iter_experiments(experiment_name: Optional[str]) -> List[mlflow.entities.Experiment]:
    if experiment_name:
        exp = mlflow.get_experiment_by_name(experiment_name)
        if exp is None:
            raise SystemExit(f"Experiment not found: {experiment_name!r}")
        return [exp]

    # Include ALL experiments (active + deleted). You can filter later in Excel/Pandas.
    # view_type: 1=ACTIVE_ONLY, 2=DELETED_ONLY, 3=ALL (mlflow.entities.ViewType)
    return list(mlflow.search_experiments(view_type=3, max_results=10000))


def _export_experiment_runs(
    experiment_id: str,
    experiment_name: str,
    out_dir: Path,
    max_results: int,
) -> Optional[Path]:
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        max_results=max_results,
        # MLflow returns newest first by default; keep deterministic order in CSV.
        order_by=["start_time ASC"],
    )
    if runs is None or runs.empty:
        return None

    csv_path = out_dir / f"{_safe_name(experiment_name)}__runs.csv"
    _write_csv(runs, csv_path)
    return csv_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Export MLflow runs to CSV (per experiment + combined).")
    parser.add_argument(
        "--tracking-uri",
        default="http://127.0.0.1:8852",
        help="MLflow tracking URI (RapidFire default: http://127.0.0.1:8852).",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path.home() / f"mlflow_exports_{_utc_stamp()}"),
        help="Output directory for CSV files.",
    )
    parser.add_argument(
        "--experiment-name",
        default=None,
        help="Optional: export only this experiment name.",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=100000,
        help="Max runs per experiment to export.",
    )
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    out_dir = _ensure_out_dir(Path(args.out_dir).expanduser().resolve())

    experiments = _iter_experiments(args.experiment_name)
    exported_paths: List[Path] = []

    combined_frames: List[pd.DataFrame] = []
    for exp in experiments:
        path = _export_experiment_runs(
            experiment_id=str(exp.experiment_id),
            experiment_name=exp.name,
            out_dir=out_dir,
            max_results=args.max_results,
        )
        if path is not None:
            exported_paths.append(path)

            df = pd.read_csv(path)
            # `mlflow.search_runs` already includes `experiment_id`.
            # Only add columns if missing, and keep them front for readability.
            if "experiment_name" not in df.columns:
                df.insert(0, "experiment_name", exp.name)
            if "experiment_id" not in df.columns:
                insert_at = 1 if "experiment_name" in df.columns else 0
                df.insert(insert_at, "experiment_id", exp.experiment_id)
            combined_frames.append(df)

    if combined_frames:
        combined = pd.concat(combined_frames, ignore_index=True)
        combined_path = out_dir / "ALL_EXPERIMENTS__runs.csv"
        _write_csv(combined, combined_path)
        exported_paths.append(combined_path)

    # Print a short summary (useful for logs / copy-paste into report).
    print(f"Tracking URI: {args.tracking_uri}")
    print(f"Output dir:   {out_dir}")
    if exported_paths:
        print("Exported:")
        for p in exported_paths:
            print(f"  - {p.name}")
    else:
        print("No runs found to export (empty MLflow).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

