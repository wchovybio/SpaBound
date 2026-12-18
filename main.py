"""Command-line entry point for running SpaBound on paired spatial multi-omics datasets.

Supports all benchmark sequencing-platform presets (`default`, `visium_adt`,
`misar_atac`, `universal`), dense and sparse (`torch.spmm`) execution, multiple
downstream clusterers (`mclust`, `kmeans`, `leiden`, `louvain`), spatial domain
visualization, and automatic evaluation when reference labels are available.
"""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import torch

from cal_metrics import DEFAULT_GT_COLS, evaluate_predictions, format_metrics_report, save_metrics
from spabound import SpaBound, construct_boundary_aware_graphs_v2, get_preset
from spabound.preprocessing import clr_normalize_each_cell, lsi, pca
from spabound.utils import clustering


FILENAME_CANDIDATES = (
    ("adata_RNA.h5ad", "adata_ADT.h5ad"),
    ("adata_rna.h5ad", "adata_adt.h5ad"),
    ("s1_adata_rna.h5ad", "s1_adata_atac.h5ad"),
    ("adata_RNA.h5ad", "adata_ATAC.h5ad"),
    ("adata_rna.h5ad", "adata_atac.h5ad"),
    ("adata_omics1.h5ad", "adata_omics2.h5ad"),
)


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_input_paths(
    file_fold: Optional[str],
    rna_path: Optional[str],
    mod2_path: Optional[str],
) -> Tuple[Path, Path]:
    if rna_path and mod2_path:
        p1, p2 = Path(rna_path), Path(mod2_path)
        for p in (p1, p2):
            if not p.is_file():
                raise FileNotFoundError(f"Input file not found: {p}")
        return p1, p2

    if not file_fold:
        raise ValueError("Provide either --file_fold or both --rna_path and --mod2_path.")

    folder = Path(file_fold)
    if not folder.is_dir():
        raise FileNotFoundError(f"Input folder not found: {folder}")

    lower_map = {child.name.lower(): child for child in folder.iterdir() if child.is_file()}
    for name1, name2 in FILENAME_CANDIDATES:
        if name1.lower() in lower_map and name2.lower() in lower_map:
            return lower_map[name1.lower()], lower_map[name2.lower()]

    h5ads = sorted(child for child in folder.iterdir() if child.is_file() and child.suffix.lower() == ".h5ad")
    if len(h5ads) == 2:
        return h5ads[0], h5ads[1]

    raise FileNotFoundError(
        f"Could not auto-detect paired .h5ad files in {folder}. "
        f"Pass --rna_path and --mod2_path explicitly."
    )


def validate_paired_adatas(adata1: sc.AnnData, adata2: sc.AnnData) -> None:
    adata1.var_names_make_unique()
    adata2.var_names_make_unique()
    if not adata1.obs_names.is_unique or not adata2.obs_names.is_unique:
        raise ValueError("Spot identifiers (obs_names) must be unique in both modalities.")
    if not adata1.obs_names.equals(adata2.obs_names):
        raise ValueError("The two AnnData files must share identical spot IDs in the exact same order.")
    for ad, name in ((adata1, "Modality 1"), (adata2, "Modality 2")):
        if "spatial" not in ad.obsm:
            raise ValueError(f"{name} is missing spatial coordinates in obsm['spatial'].")
        coords = np.asarray(ad.obsm["spatial"], dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] < 2 or not np.isfinite(coords).all():
            raise ValueError(f"{name} obsm['spatial'] must be finite with at least two coordinate columns.")


def preprocess_modalities(
    adata1: sc.AnnData,
    adata2: sc.AnnData,
    data_type: str,
    pca_dims: Optional[int] = None,
) -> Tuple[sc.AnnData, sc.AnnData]:
    """Preprocess RNA+ADT or RNA+ATAC following the unified SpaBound protocol."""
    a1 = adata1.copy()
    a2 = adata2.copy()

    if data_type == "precomputed":
        for ad, name in ((a1, "Modality 1"), (a2, "Modality 2")):
            if "feat" not in ad.obsm:
                raise KeyError(f"--data_type precomputed requires obsm['feat'] in {name}.")
        return a1, a2

    if data_type == "RNA+ADT":
        default_d = 50 if a2.n_vars >= 51 else min(30, max(1, a2.n_vars - 1))
        d_target = int(pca_dims) if pca_dims is not None else default_d

        # RNA
        if a1.n_obs >= 20:
            sc.pp.filter_genes(a1, min_cells=10)
        n_top = min(3000, a1.n_vars)
        used_hvg = False
        if a1.n_vars > 50:
            try:
                sc.pp.highly_variable_genes(a1, flavor="seurat_v3", n_top_genes=n_top)
                used_hvg = True
            except Exception:
                used_hvg = False
        sc.pp.normalize_total(a1, target_sum=1e4)
        sc.pp.log1p(a1)
        sc.pp.scale(a1)
        a1_use = a1[:, a1.var["highly_variable"]].copy() if used_hvg else a1
        d1 = min(d_target, a1_use.n_vars, max(1, a1_use.n_obs - 1))
        a1.obsm["feat"] = np.asarray(pca(a1_use, n_comps=d1), dtype=np.float32)

        # ADT
        a2 = clr_normalize_each_cell(a2)
        sc.pp.scale(a2)
        d2 = min(d_target, max(1, a2.n_vars - 1) if a2.n_vars > 1 else 1, max(1, a2.n_obs - 1))
        a2.obsm["feat"] = np.asarray(pca(a2, n_comps=d2), dtype=np.float32)
        return a1, a2

    if data_type == "RNA+ATAC":
        d_target = int(pca_dims) if pca_dims is not None else 50

        # RNA
        if a1.n_obs >= 20:
            sc.pp.filter_genes(a1, min_cells=10)
        n_top = min(3000, a1.n_vars)
        used_hvg = False
        if a1.n_vars > 50:
            try:
                sc.pp.highly_variable_genes(a1, flavor="seurat_v3", n_top_genes=n_top)
                used_hvg = True
            except Exception:
                used_hvg = False
        sc.pp.normalize_total(a1, target_sum=1e4)
        sc.pp.log1p(a1)
        sc.pp.scale(a1)
        a1_use = a1[:, a1.var["highly_variable"]].copy() if used_hvg else a1
        d1 = min(d_target, a1_use.n_vars, max(1, a1_use.n_obs - 1))
        a1.obsm["feat"] = np.asarray(pca(a1_use, n_comps=d1), dtype=np.float32)

        # ATAC
        if "X_lsi" not in a2.obsm:
            n_lsi = min(d_target + 1, a2.n_vars, max(2, a2.n_obs - 1))
            lsi(a2, use_highly_variable=False, n_components=n_lsi)
        a2.obsm["feat"] = np.asarray(a2.obsm["X_lsi"].copy(), dtype=np.float32)
        return a1, a2

    raise ValueError(f"Unsupported --data_type '{data_type}'.")


def save_spatial_visualization(
    coords: np.ndarray,
    labels: np.ndarray,
    out_path: str | Path,
    title: str = "SpaBound Spatial Domains",
) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    xy = np.asarray(coords, dtype=np.float64)
    uniq = sorted(set(labels.tolist()), key=lambda x: (str(x).zfill(6)))
    cmap = plt.get_cmap("tab20" if len(uniq) <= 20 else "gist_ncar")
    spot_size = max(4.0, min(42.0, 26000.0 / max(1, xy.shape[0])))

    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=200)
    for idx, lab in enumerate(uniq):
        mask = labels == lab
        color = cmap(idx / max(1, len(uniq) - 1)) if len(uniq) > 20 else cmap(idx % 20)
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=spot_size,
            color=color,
            edgecolors="none",
            label=str(lab),
        )
    ax.set_aspect("equal", adjustable="box")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color("#444444")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.legend(
        title="Domain",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=False,
        markerscale=1.4,
        fontsize=8,
        title_fontsize=8.5,
    )
    fig.tight_layout()
    fig.savefig(p, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SpaBound on a paired spatial multi-omics dataset."
    )
    parser.add_argument("--file_fold", default=None, type=str, help="Folder containing paired .h5ad files.")
    parser.add_argument("--rna_path", default=None, type=str, help="Explicit path to modality-1 (RNA) .h5ad.")
    parser.add_argument("--mod2_path", default=None, type=str, help="Explicit path to modality-2 (ADT/ATAC) .h5ad.")
    parser.add_argument(
        "--data_type",
        default="RNA+ADT",
        choices=["RNA+ADT", "RNA+ATAC", "precomputed"],
        help="Input modality pair or precomputed obsm['feat'].",
    )
    parser.add_argument(
        "--preset",
        default="default",
        choices=["default", "visium_adt", "misar_atac", "universal"],
        help="Official SpaBound sequencing-platform hyperparameter preset.",
    )
    parser.add_argument("--n_clusters", required=True, type=int, help="Target number of spatial domains.")
    parser.add_argument(
        "--cluster_method",
        default="mclust",
        choices=["mclust", "kmeans", "leiden", "louvain"],
        help="Downstream clustering algorithm (default: mclust).",
    )
    parser.add_argument("--cluster_pca_dims", default=20, type=int, help="PCA dimensions before clustering (default: 20).")
    parser.add_argument("--cluster_seed", default=2020, type=int, help="Random seed for downstream clustering.")
    parser.add_argument("--pca_dims", default=None, type=int, help="Optional feature PCA/LSI dimensionality override.")
    parser.add_argument("--seed", default=2022, type=int, help="Training random seed (default: 2022).")
    parser.add_argument("--preprocess_seed", default=42, type=int, help="Preprocessing random seed (default: 42).")
    parser.add_argument("--device", default="auto", type=str, help="PyTorch device: 'auto', 'cuda', or 'cpu'.")
    parser.add_argument("--use_sparse", action="store_true", help="Enable linear-memory sparse torch.spmm execution.")

    # Optional overrides over preset parameters
    parser.add_argument("--epochs", default=None, type=int)
    parser.add_argument("--lr", default=None, type=float)
    parser.add_argument("--weight_decay", default=None, type=float)
    parser.add_argument("--k_s", default=None, type=int, help="Spatial boundary graph neighbors.")
    parser.add_argument("--beta_s", default=None, type=float, help="Spatial gradient attenuation strength.")
    parser.add_argument("--k_c", default=None, type=int, help="Spatial candidate pool size for feature graph.")
    parser.add_argument("--k_f", default=None, type=int, help="Spatially constrained feature graph neighbors.")
    parser.add_argument("--beta_f", default=None, type=float, help="Feature discrepancy attenuation strength.")
    parser.add_argument("--edge_weight", default=None, type=float, help="Normalized Charbonnier edge loss weight.")
    parser.add_argument("--gamma_init", default=None, type=float, help="ScaleNorm initial modality gain.")
    parser.add_argument("--kl_weight", default=None, type=float, help="KL regularization weight.")
    parser.add_argument("--recon_weight_omics1", default=None, type=float, help="Modality-1 reconstruction weight.")
    parser.add_argument("--recon_weight_omics2", default=None, type=float, help="Modality-2 reconstruction weight.")

    # Outputs and optional evaluation
    parser.add_argument("--txt_out_path", default="results/spabound_clusters.txt", type=str)
    parser.add_argument("--vis_out_path", default="results/spabound_spatial.png", type=str)
    parser.add_argument("--emb_out_path", default=None, type=str, help="Optional .npy or .h5ad embedding output path.")
    parser.add_argument("--gt_key", default=None, type=str, help="Optional obs column name with reference labels.")
    parser.add_argument("--metrics_out_path", default=None, type=str, help="Optional .txt or .json evaluation summary.")
    parser.add_argument("--verbose", action="store_true", help="Show training progress bar and graph summaries.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    p1, p2 = resolve_input_paths(args.file_fold, args.rna_path, args.mod2_path)
    print(f"[SpaBound] Loading paired modalities:\n  omics1: {p1}\n  omics2: {p2}\n  device: {device}")

    setup_seed(args.preprocess_seed)
    raw1 = sc.read_h5ad(p1)
    raw2 = sc.read_h5ad(p2)
    validate_paired_adatas(raw1, raw2)

    adata1, adata2 = preprocess_modalities(raw1, raw2, data_type=args.data_type, pca_dims=args.pca_dims)

    graph_cfg, train_cfg = get_preset(args.preset)
    if args.k_s is not None:
        graph_cfg["n_neighbors_spatial"] = args.k_s
    if args.beta_s is not None:
        graph_cfg["beta_spatial"] = args.beta_s
    if args.k_c is not None:
        graph_cfg["spatial_candidates_k"] = args.k_c
    if args.k_f is not None:
        graph_cfg["n_neighbors_feature"] = args.k_f
    if args.beta_f is not None:
        graph_cfg["beta_feature"] = args.beta_f

    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.lr is not None:
        train_cfg["learning_rate"] = args.lr
    if args.weight_decay is not None:
        train_cfg["weight_decay"] = args.weight_decay
    if args.edge_weight is not None:
        train_cfg["edge_preserving_weight"] = args.edge_weight
    if args.gamma_init is not None:
        train_cfg["gamma_init"] = args.gamma_init
    if args.kl_weight is not None:
        train_cfg["kl_weight"] = args.kl_weight
    if args.recon_weight_omics1 is not None:
        train_cfg["recon_weight_omics1"] = args.recon_weight_omics1
    if args.recon_weight_omics2 is not None:
        train_cfg["recon_weight_omics2"] = args.recon_weight_omics2

    # Clamp graph neighborhood sizes safely for tiny synthetic inputs
    max_k = max(1, adata1.n_obs - 1)
    graph_cfg["n_neighbors_spatial"] = min(int(graph_cfg["n_neighbors_spatial"]), max_k)
    graph_cfg["spatial_candidates_k"] = min(int(graph_cfg["spatial_candidates_k"]), max_k)
    graph_cfg["n_neighbors_feature"] = min(
        int(graph_cfg["n_neighbors_feature"]),
        int(graph_cfg["spatial_candidates_k"]),
    )

    graphs = construct_boundary_aware_graphs_v2(
        adata1,
        adata2,
        verbose=args.verbose,
        **graph_cfg,
    )
    data = {"adata_omics1": adata1, "adata_omics2": adata2, **graphs}

    trainer = SpaBound(
        data,
        device=device,
        random_seed=args.seed,
        use_sparse=args.use_sparse,
        verbose=args.verbose,
        **train_cfg,
    )
    output = trainer.train()
    adata1.obsm["SpaBound"] = output["SpaBound"]

    clustering(
        adata1,
        n_clusters=args.n_clusters,
        key="SpaBound",
        add_key="SpaBound",
        method=args.cluster_method,
        use_pca=True,
        n_comps=args.cluster_pca_dims,
        random_seed=args.cluster_seed,
    )
    pred_labels = adata1.obs["SpaBound"].astype(str).to_numpy()

    txt_path = Path(args.txt_out_path)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    txt_path.write_text("\n".join(pred_labels.tolist()) + "\n", encoding="utf-8")
    print(f"[SpaBound] Saved cluster labels to {txt_path}")

    if args.vis_out_path:
        save_spatial_visualization(
            coords=np.asarray(adata1.obsm["spatial"]),
            labels=pred_labels,
            out_path=args.vis_out_path,
            title=f"SpaBound ({args.preset}, K={args.n_clusters})",
        )
        print(f"[SpaBound] Saved spatial domain plot to {args.vis_out_path}")

    if args.emb_out_path:
        emb_p = Path(args.emb_out_path)
        emb_p.parent.mkdir(parents=True, exist_ok=True)
        if emb_p.suffix.lower() == ".h5ad":
            adata1.write_h5ad(emb_p)
        else:
            np.save(emb_p, output["SpaBound"])
        print(f"[SpaBound] Saved embeddings to {emb_p}")

    gt_col = args.gt_key
    if gt_col is None:
        gt_col = next((c for c in DEFAULT_GT_COLS if c in raw1.obs.columns), None)
    if gt_col is not None and gt_col in raw1.obs.columns:
        metrics = evaluate_predictions(
            y_true=raw1.obs[gt_col].to_numpy(),
            y_pred=pred_labels,
            coords=np.asarray(adata1.obsm["spatial"]),
        )
        print(format_metrics_report(metrics), end="")
        if args.metrics_out_path:
            save_metrics(metrics, args.metrics_out_path)
            print(f"[SpaBound] Saved metrics to {args.metrics_out_path}")


if __name__ == "__main__":
    main()
