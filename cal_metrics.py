"""Evaluation utility for SpaBound clustering and boundary-fidelity metrics.

Computes the five non-redundant clustering metrics reported in the paper
(NMI, AMI, ARI, FMI, Completeness) and, when spatial coordinates are supplied,
the four boundary-fidelity metrics (Boundary-ARI, Cross-Boundary Leakage,
Interior Consistency, and Balanced Edge Accuracy).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    completeness_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import NearestNeighbors


DEFAULT_GT_COLS = ("ground_truth", "Joint_clusters", "domain", "cluster", "label")
DEFAULT_PRED_COLS = ("SpaBound", "prediction", "cluster", "mclust", "label")


def _as_label_array(labels: Sequence) -> np.ndarray:
    arr = np.asarray(labels)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    # Factorize cleanly so string, categorical, and integer labels all work identically.
    codes, _ = pd.factorize(pd.Series(arr).astype(str), sort=True)
    return codes


def compute_clustering_metrics(y_true: Sequence, y_pred: Sequence) -> Dict[str, float]:
    """Compute the five non-redundant clustering metrics in [0, 1]."""
    yt = _as_label_array(y_true)
    yp = _as_label_array(y_pred)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"Label length mismatch: ground truth has {yt.shape[0]} spots, predictions have {yp.shape[0]}."
        )
    return {
        "NMI": float(normalized_mutual_info_score(yt, yp)),
        "AMI": float(adjusted_mutual_info_score(yt, yp)),
        "ARI": float(adjusted_rand_score(yt, yp)),
        "FMI": float(fowlkes_mallows_score(yt, yp)),
        "Completeness": float(completeness_score(yt, yp)),
    }


def compute_boundary_metrics(
    coords: np.ndarray,
    y_true: Sequence,
    y_pred: Sequence,
    k: int = 6,
    tau: float = 0.3,
    min_hetero: int = 2,
) -> Dict[str, float]:
    """Compute coordinate-only kNN boundary-fidelity metrics (k=6, tau=0.3, m=2)."""
    xy = np.asarray(coords, dtype=np.float64)
    yt = _as_label_array(y_true)
    yp = _as_label_array(y_pred)
    n = yt.shape[0]
    if xy.ndim != 2 or xy.shape[0] != n:
        raise ValueError(
            f"Spatial coordinate shape {xy.shape} does not match {n} spot labels."
        )

    k_eff = min(int(k), max(1, n - 1))
    nbrs = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean").fit(xy)
    _, indices = nbrs.kneighbors(xy)
    knn = indices[:, 1:]  # [N, k_eff] directed neighbors excluding self

    # Boundary spots based on directed kNN heterogeneous neighbor count/fraction
    hetero_counts = (yt[knn] != yt[:, None]).sum(axis=1)
    hetero_ratio = hetero_counts / float(k_eff)
    boundary_mask = (hetero_ratio >= float(tau)) & (hetero_counts >= int(min_hetero))
    n_boundary = int(boundary_mask.sum())
    if n_boundary >= 2:
        bari = float(adjusted_rand_score(yt[boundary_mask], yp[boundary_mask]))
    else:
        bari = float("nan")

    # Symmetrized undirected edge set E = {(u, v) : u < v}
    src = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    dst = knn.reshape(-1).astype(np.int64)
    u = np.minimum(src, dst)
    v = np.maximum(src, dst)
    non_self = u != v
    edges = np.unique(np.stack([u[non_self], v[non_self]], axis=1), axis=0)

    cross_mask = yt[edges[:, 0]] != yt[edges[:, 1]]
    within_mask = ~cross_mask
    n_cross = int(cross_mask.sum())
    n_within = int(within_mask.sum())

    same_pred = yp[edges[:, 0]] == yp[edges[:, 1]]
    leakage = float(same_pred[cross_mask].mean()) if n_cross > 0 else float("nan")
    interior = float(same_pred[within_mask].mean()) if n_within > 0 else float("nan")
    balanced = (
        float(0.5 * (interior + (1.0 - leakage)))
        if (np.isfinite(interior) and np.isfinite(leakage))
        else float("nan")
    )

    return {
        "bARI": bari,
        "Leakage": leakage,
        "Interior_Consistency": interior,
        "Balanced_Edge_Accuracy": balanced,
        "n_boundary_spots": n_boundary,
        "n_cross_edges": n_cross,
        "n_within_edges": n_within,
    }


def evaluate_predictions(
    y_true: Sequence,
    y_pred: Sequence,
    coords: Optional[np.ndarray] = None,
    k: int = 6,
    tau: float = 0.3,
    min_hetero: int = 2,
) -> Dict[str, float]:
    """Compute clustering metrics and optional boundary-fidelity metrics."""
    metrics = compute_clustering_metrics(y_true, y_pred)
    if coords is not None:
        metrics.update(
            compute_boundary_metrics(
                coords=coords,
                y_true=y_true,
                y_pred=y_pred,
                k=k,
                tau=tau,
                min_hetero=min_hetero,
            )
        )
    return metrics


def _load_labels(
    path: str | Path,
    col: Optional[str],
    default_cols: Tuple[str, ...],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Load spot labels (and optional spatial coordinates from .h5ad)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".h5ad":
        import scanpy as sc

        adata = sc.read_h5ad(p)
        target_col = col
        if target_col is None:
            target_col = next((c for c in default_cols if c in adata.obs.columns), None)
        if target_col is None or target_col not in adata.obs.columns:
            raise KeyError(
                f"Could not find label column in {p}. Specify --gt_col/--pred_col; "
                f"available columns: {list(adata.obs.columns)}"
            )
        coords = np.asarray(adata.obsm["spatial"]) if "spatial" in adata.obsm else None
        return adata.obs[target_col].to_numpy(), coords

    if suffix == ".csv":
        df = pd.read_csv(p)
        target_col = col
        if target_col is None:
            target_col = next((c for c in default_cols if c in df.columns), df.columns[-1])
        if target_col not in df.columns:
            raise KeyError(f"Column '{target_col}' not found in {p}. Available: {list(df.columns)}")
        return df[target_col].to_numpy(), None

    lines = [line.strip() for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return np.asarray(lines), None


def _load_coords(path: str | Path) -> np.ndarray:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".h5ad":
        import scanpy as sc

        adata = sc.read_h5ad(p)
        if "spatial" not in adata.obsm:
            raise KeyError(f"{p} does not contain obsm['spatial'].")
        return np.asarray(adata.obsm["spatial"], dtype=np.float64)
    if suffix == ".npy":
        return np.asarray(np.load(p), dtype=np.float64)
    df = pd.read_csv(p)
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        raise ValueError(f"Expected at least two numeric spatial coordinate columns in {p}.")
    return num_df.iloc[:, :2].to_numpy(dtype=np.float64)


def format_metrics_report(metrics: Dict[str, float]) -> str:
    lines = ["=== SpaBound Evaluation Metrics ==="]
    for key in ("NMI", "AMI", "ARI", "FMI", "Completeness"):
        if key in metrics:
            val = metrics[key]
            lines.append(f"{key:<24s}: {val:.6f} ({val * 100.0:.2f}%)")
    for key in ("bARI", "Leakage", "Interior_Consistency", "Balanced_Edge_Accuracy"):
        if key in metrics:
            lines.append(f"{key:<24s}: {metrics[key]:.6f}")
    for key in ("n_boundary_spots", "n_cross_edges", "n_within_edges"):
        if key in metrics:
            lines.append(f"{key:<24s}: {int(metrics[key])}")
    return "\n".join(lines) + "\n"


def save_metrics(metrics: Dict[str, float], save_path: str | Path) -> None:
    p = Path(save_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    else:
        p.write_text(format_metrics_report(metrics), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SpaBound cluster predictions against ground-truth labels."
    )
    parser.add_argument(
        "--GT_path",
        required=True,
        type=str,
        help="Path to ground-truth labels (.txt, .csv, or .h5ad).",
    )
    parser.add_argument(
        "--our_path",
        required=True,
        type=str,
        help="Path to predicted cluster labels (.txt or .csv).",
    )
    parser.add_argument("--gt_col", default=None, type=str, help="Ground-truth column for .csv/.h5ad.")
    parser.add_argument("--pred_col", default=None, type=str, help="Prediction column for .csv.")
    parser.add_argument(
        "--spatial_path",
        default=None,
        type=str,
        help="Optional spatial coordinates (.h5ad, .npy, or .csv) for boundary-fidelity metrics.",
    )
    parser.add_argument("--k_boundary", default=6, type=int, help="Spatial kNN degree for boundary graph (default: 6).")
    parser.add_argument("--save_path", default=None, type=str, help="Optional output file (.txt or .json).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    y_true, gt_coords = _load_labels(args.GT_path, args.gt_col, DEFAULT_GT_COLS)
    y_pred, _ = _load_labels(args.our_path, args.pred_col, DEFAULT_PRED_COLS)

    coords = _load_coords(args.spatial_path) if args.spatial_path is not None else gt_coords
    metrics = evaluate_predictions(y_true, y_pred, coords=coords, k=args.k_boundary)
    report = format_metrics_report(metrics)
    print(report, end="")
    if args.save_path:
        save_metrics(metrics, args.save_path)
        print(f"Saved metrics to {args.save_path}")


if __name__ == "__main__":
    main()
