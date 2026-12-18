"""Synthetic CPU end-to-end tests for main.py and cal_metrics.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from anndata import AnnData

from cal_metrics import compute_boundary_metrics, compute_clustering_metrics, evaluate_predictions


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_grid_adatas(tmp_path: Path, with_counts: bool = False):
    rng = np.random.default_rng(7)
    n = 36
    coords = np.column_stack(np.unravel_index(np.arange(n), (6, 6))).astype(np.float32)
    labels = np.where(coords[:, 0] >= 3, "DomainB", "DomainA")
    domains = (coords[:, 0] >= 3).astype(np.float32)

    if with_counts:
        # Nonnegative synthetic counts for RNA (40 genes) and ADT (12 proteins)
        lam1 = np.where(domains[:, None] > 0.5, 8.0, 2.0)
        lam2 = np.where(domains[:, None] > 0.5, 3.0, 10.0)
        x1 = rng.poisson(lam1, size=(n, 40)).astype(np.float32)
        x2 = rng.poisson(lam2, size=(n, 12)).astype(np.float32)
        a1 = AnnData(x1)
        a2 = AnnData(x2)
    else:
        f1 = (rng.normal(size=(n, 10)) + 2.5 * domains[:, None]).astype(np.float32)
        f2 = (rng.normal(size=(n, 8)) - 2.5 * domains[:, None]).astype(np.float32)
        a1 = AnnData(f1.copy())
        a2 = AnnData(f2.copy())
        a1.obsm["feat"] = f1
        a2.obsm["feat"] = f2

    a1.obs_names = [f"spot_{i}" for i in range(n)]
    a2.obs_names = list(a1.obs_names)
    a1.obsm["spatial"] = coords.copy()
    a2.obsm["spatial"] = coords.copy()
    a1.obs["ground_truth"] = labels

    p1 = tmp_path / "adata_RNA.h5ad"
    p2 = tmp_path / "adata_ADT.h5ad"
    a1.write_h5ad(p1)
    a2.write_h5ad(p2)
    return p1, p2, coords, labels


def test_metrics_perfect_and_degenerate():
    coords = np.column_stack(np.unravel_index(np.arange(36), (6, 6))).astype(np.float64)
    y_true = (coords[:, 0] >= 3).astype(int)

    perfect = evaluate_predictions(y_true, y_true, coords=coords)
    for k in ("NMI", "AMI", "ARI", "FMI", "Completeness", "bARI", "Interior_Consistency", "Balanced_Edge_Accuracy"):
        assert np.isclose(perfect[k], 1.0)
    assert np.isclose(perfect["Leakage"], 0.0)
    assert perfect["n_boundary_spots"] > 0
    assert perfect["n_cross_edges"] > 0

    const_pred = np.zeros_like(y_true)
    cm = compute_clustering_metrics(y_true, const_pred)
    bm = compute_boundary_metrics(coords, y_true, const_pred)
    assert np.isclose(cm["ARI"], 0.0)
    assert np.isclose(bm["Leakage"], 1.0)
    assert np.isclose(bm["Interior_Consistency"], 1.0)
    assert np.isclose(bm["Balanced_Edge_Accuracy"], 0.5)


def test_main_and_cal_metrics_cli_precomputed(tmp_path):
    p1, _p2, _coords, _labels = _make_synthetic_grid_adatas(tmp_path, with_counts=False)
    out_txt = tmp_path / "out" / "clusters.txt"
    out_png = tmp_path / "out" / "spatial.png"
    out_emb = tmp_path / "out" / "emb.npy"
    out_metrics = tmp_path / "out" / "metrics.json"

    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "main.py"),
            "--file_fold",
            str(tmp_path),
            "--data_type",
            "precomputed",
            "--preset",
            "default",
            "--epochs",
            "2",
            "--n_clusters",
            "2",
            "--cluster_method",
            "kmeans",
            "--device",
            "cpu",
            "--txt_out_path",
            str(out_txt),
            "--vis_out_path",
            str(out_png),
            "--emb_out_path",
            str(out_emb),
            "--metrics_out_path",
            str(out_metrics),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"main.py failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert out_txt.is_file() and len(out_txt.read_text(encoding="utf-8").splitlines()) == 36
    assert out_png.is_file() and out_png.stat().st_size > 1000
    assert out_emb.is_file() and np.load(out_emb).shape == (36, 32)
    assert out_metrics.is_file()

    eval_out = tmp_path / "out" / "eval.txt"
    res2 = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "cal_metrics.py"),
            "--GT_path",
            str(p1),
            "--gt_col",
            "ground_truth",
            "--our_path",
            str(out_txt),
            "--save_path",
            str(eval_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, f"cal_metrics.py failed:\n{res2.stderr}"
    report = eval_out.read_text(encoding="utf-8")
    for token in ("NMI", "AMI", "ARI", "FMI", "Completeness", "bARI", "Leakage", "Balanced_Edge_Accuracy"):
        assert token in report


def test_main_cli_rna_adt_sparse(tmp_path):
    _make_synthetic_grid_adatas(tmp_path, with_counts=True)
    out_txt = tmp_path / "sparse_out" / "clusters.txt"
    out_png = tmp_path / "sparse_out" / "spatial.png"
    res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "main.py"),
            "--file_fold",
            str(tmp_path),
            "--data_type",
            "RNA+ADT",
            "--preset",
            "visium_adt",
            "--use_sparse",
            "--epochs",
            "2",
            "--n_clusters",
            "2",
            "--cluster_method",
            "kmeans",
            "--device",
            "cpu",
            "--txt_out_path",
            str(out_txt),
            "--vis_out_path",
            str(out_png),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"main.py sparse failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert out_txt.is_file() and len(out_txt.read_text(encoding="utf-8").splitlines()) == 36
    assert out_png.is_file() and out_png.stat().st_size > 1000
