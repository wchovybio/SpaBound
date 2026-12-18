# SpaBound

**SpaBound: Boundary-Aware Graph Variational Learning for Spatial Multi-Omics Integration and Domain Identification**

SpaBound is a strictly permutation-equivariant, boundary-aware graph variational framework for spatial multi-omics integration (e.g., RNA+ADT and RNA+ATAC) and spatial domain identification. By estimating local molecular boundary strength from variance-preserving fused multimodal gradients prior to message passing, SpaBound attenuates likely cross-boundary edges in both spatial and spatially constrained feature graphs, couples residual APPNP encoders with scale-normalized view-level pooled attention (`ScaleNormViewFusion`), and learns a shared variational consensus embedding ($d_{\mathrm{sh}}=32$) regularized by a total-edge-weight-normalized Charbonnier penalty with native linear-memory sparse `torch.spmm` support.

![SpaBound Framework](./Pic/framework.png)

## Key Highlights

- **Continuous multimodal boundary attenuation**: Variance-preserving scalar scaling (`whiten=False`) estimates normalized multimodal feature gradients to exponentially attenuate cross-boundary edges in both spatial and spatially constrained feature graphs before propagation.
- **Strictly permutation-equivariant `ScaleNormViewFusion`**: Dual-branch residual APPNP encoders ($K=2, \alpha=0.25$) are fused via per-spot $L_2$ view normalization, view-level pooled softmax attention ($\alpha_s^{(m)} + \alpha_f^{(m)} = 1$), and learnable modality gain $\gamma^{(m)}$ (verified to floating-point precision $\le 4.8\times 10^{-7}$ across all benchmarks).
- **Scale-invariant variational consensus & sparse execution**: Shared diagonal-Gaussian variational fusion ($d_{\mathrm{sh}}=32$, no unused auxiliary/private branches) trained with KL annealing and total-edge-weight-normalized Charbonnier regularization scales linearly in GPU memory via `torch.spmm` to 30,000+ spots (`741 MiB`, `4.97 s / 100 epochs`).
- **One-command CLI + Python API + Jupyter workflows**: Reproducible `main.py`, `cal_metrics.py`, `run.sh`, installable `spabound` package, interactive notebooks, and an automated 26-test verification suite.

## Dependencies & Installation

SpaBound is validated on **Python 3.10–3.11** (reference validation: Python 3.11.3, PyTorch 2.1.0, CUDA 12.1).

1. Create a virtual environment:

```bash
conda create -n spabound python=3.11 -y
conda activate spabound
```

2. Install the appropriate CPU or CUDA build of [PyTorch](https://pytorch.org/get-started/locally/), then install dependencies and the local package:

```bash
pip install -r requirements.txt
pip install -e .
```

> Exact validated package versions are recorded in [`requirements-tested.txt`](./requirements-tested.txt).

3. *(Optional, for R `mclust` clustering used in the paper protocol)* Install R, the `mclust` package (`install.packages("mclust")`), and `rpy2`:

```bash
pip install -e ".[mclust]"
```

> R is only required when `--cluster_method mclust` is selected. Without R, you can directly run `--cluster_method kmeans` or `--cluster_method leiden` (install `pip install -e ".[leiden]"` for Leiden).

## Data

Benchmark `.h5ad` files are not bundled in this repository. Please obtain the public spatial multi-omics datasets from their original releases and place each paired `.h5ad` dataset under `./data/<dataset>/` (see [`data/README.md`](./data/README.md)):

- **Human Lymph Node A1 & D1 (10x Visium RNA+ADT)**: [SpatialGlue (Long et al., *Nat. Methods* 2024)](https://github.com/JinmiaoChenLab/SpatialGlue) -> `./data/hln_a1/`, `./data/hln_d1/`
- **Mouse Embryo E13.5 (DBiT-seq RNA+ATAC)**: [Zhang et al., *Nature* 2023](https://www.nature.com/articles/s41586-023-05795-1) -> `./data/mouse_embryo/`
- **Mouse Brain E18.5 (MISAR-seq RNA+ATAC)**: [Jiang et al., *Nat. Methods* 2023](https://www.nature.com/articles/s41592-023-01884-1) -> `./data/mouse_brain_e18_5/`
- **Human Glioblastoma FFPE (10x Visium CytAssist RNA+ADT)**: [10x Genomics Public Dataset](https://www.10xgenomics.com/datasets/gene-and-protein-expression-library-of-human-glioblastoma-cytassist-ffpe-2-standard) -> `./data/human_gbm/`

Each dataset folder contains two spot-aligned `.h5ad` files sharing identical `obs_names` in the same order and finite 2D coordinates in `.obsm['spatial']`.

## Quick Start

### 1. Verify installation (CPU, no external data or R required)

```bash
pytest tests -v
```

### 2. Run benchmark experiments via `run.sh`

For the simulated benchmark, Human Lymph Node A1/D1, Mouse Brain E18.5, Mouse Embryo E13.5, and Human Glioblastoma sections, inspect or run [`run.sh`](./run.sh):

```bash
bash run.sh
```

Cluster labels (`.txt`), spatial domain plots (`.png`), and evaluation summaries (`NMI`, `AMI`, `ARI`, `FMI`, `Completeness`, `bARI`, `Leakage`, `Interior_Consistency`, `Balanced_Edge_Accuracy`) are saved under `./results/`.

### 3. Interactive Jupyter notebooks

| Notebook | Platform / Modalities | Preset |
|---|---|---|
| [HLN A1](examples/spabound_hln_a1.ipynb) | 10x Visium (RNA + ADT) | `visium_adt` |
| [HLN D1](examples/spabound_hln_d1.ipynb) | 10x Visium (RNA + ADT) | `visium_adt` |
| [Mouse Brain E18.5](examples/spabound_mouse_brain_e18_5.ipynb) | MISAR-seq (RNA + ATAC) | `misar_atac` |
| [Mouse Embryo E13.5](examples/spabound_mouse_embryo.ipynb) | DBiT-seq (RNA + ATAC) | `default` |

See [`examples/README.md`](./examples/README.md) for notebook instructions.

## Sequencing-Platform Presets

All presets share the identical SpaBound architecture (`dim_output=160`, `appnp_hidden=128`, `K=2`, `alpha=0.25`, `n_latent_shared=32`, `attn_mode='view_pool'`, `whiten=False`, `normalize_edge_loss=True`, `lr=2e-4`, `kl_weight=0.005`):

| Preset | Target Datasets / Platform | $k_s$ | $\beta_s$ | $k_c$ | $k_f$ | $\beta_f$ | $\lambda_{\mathrm{edge}}$ | $\gamma_0$ | $w_{\mathrm{rec},2}$ | Epochs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `default` | Simulation (7 domains), Mouse Embryo E13.5 (DBiT-seq) | 6 | 0.8 | 40 | 15 | 0.6 | 0.25 | 8.0 | 1.0 | 300 |
| `visium_adt` | HLN A1, HLN D1, Human GBM (10x Visium RNA+ADT) | 12 | 0.8 | 40 | 15 | 0.6 | 0.50 | 2.0 | 1.0 | 400 |
| `misar_atac` | Mouse Brain E18.5 (MISAR-seq RNA+ATAC) | 6 | 0.8 | 40 | 15 | 0.6 | 1.00 | 8.0 | 10.0 | 400 |
| `universal` | Single zero-tuning preset across all 5 benchmarks | 6 | 0.8 | 40 | 15 | 0.6 | 0.50 | 1.0\* | 1.0 | 300 |

\*`universal` sets `l2_normalize_views=False`.

## Applying SpaBound to Custom Datasets

### Command-line interface (`main.py` & `cal_metrics.py`)

Ensure both modalities are stored as spot-aligned `anndata.AnnData` `.h5ad` files with spatial coordinates in `.obsm['spatial']`, then run:

```bash
python main.py \
  --file_fold ./data/your_dataset \
  --data_type RNA+ADT \
  --preset visium_adt \
  --n_clusters 10 \
  --cluster_method mclust \
  --use_sparse \
  --vis_out_path results/custom_domains.png \
  --txt_out_path results/custom_clusters.txt \
  --emb_out_path results/custom_spabound.h5ad
```

Evaluate predicted labels against ground-truth labels (with optional spatial coordinates for boundary-fidelity metrics):

```bash
python cal_metrics.py \
  --GT_path ./data/your_dataset/adata_RNA.h5ad \
  --gt_col ground_truth \
  --our_path results/custom_clusters.txt \
  --save_path results/custom_metrics.txt
```

### Python API

```python
import torch
from spabound import SpaBound, construct_boundary_aware_graphs_v2, get_preset
from spabound.utils import clustering

# Prepare aligned AnnData objects with preprocessed features in .obsm["feat"]
# and 2D coordinates in .obsm["spatial"]
graph_cfg, train_cfg = get_preset("default")  # or "visium_adt", "misar_atac", "universal"

graphs = construct_boundary_aware_graphs_v2(adata_omics1, adata_omics2, **graph_cfg)
data = {"adata_omics1": adata_omics1, "adata_omics2": adata_omics2, **graphs}

trainer = SpaBound(
    data,
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    random_seed=2022,
    use_sparse=False,  # set True for large tissues (e.g., >5,000 spots)
    **train_cfg,
)
result = trainer.train()
adata_omics1.obsm["SpaBound"] = result["SpaBound"]

clustering(
    adata_omics1,
    n_clusters=14,
    key="SpaBound",
    add_key="SpaBound",
    method="mclust",  # or "kmeans", "leiden", "louvain"
    use_pca=True,
    n_comps=20,
)
```

## Repository Structure

```text
SpaBound/
├── Pic/
│   └── framework.png                # SpaBound architecture overview
├── spabound/                        # Installable Python package
│   ├── __init__.py
│   ├── model.py                     # Residual APPNP, ScaleNormViewFusion, SharedVariationalFusion
│   ├── graph_v2.py                  # Continuous boundary-aware spatial & feature graph construction
│   ├── graph.py                     # Legacy graph helper (retained for compatibility)
│   ├── losses.py                    # Scale-invariant Charbonnier edge loss & KL annealing
│   ├── trainer.py                   # Dense & sparse (torch.spmm) SpaBound trainer
│   ├── presets.py                   # Official sequencing-platform hyperparameter presets
│   ├── preprocessing.py             # RNA PCA, ADT CLR+PCA, ATAC LSI
│   └── utils.py                     # mclust, KMeans, Leiden, Louvain clustering & plotting
├── main.py                          # Unified CLI for benchmark & custom spatial multi-omics datasets
├── cal_metrics.py                   # Clustering (NMI/AMI/ARI/FMI/Compl.) & boundary metrics CLI
├── run.sh                           # One-command reproducible benchmark script
├── examples/                        # Four clean Jupyter notebooks (HLN A1/D1, E18.5, E13.5)
├── tests/                           # Automated invariance, smoke, notebook, and CLI unit tests
├── docs/                            # Release notes, reproduction summary, and AGPL-3.0 license text
├── requirements.txt                 # Direct Python dependencies
├── requirements-tested.txt          # Validated environment package versions
└── pyproject.toml                   # Package build metadata
```

## Citation

If you find SpaBound useful in your research, please cite:

```bibtex
@article{lu2026spabound,
  title={SpaBound: Boundary-Aware Graph Variational Learning for Spatial Multi-Omics Integration and Domain Identification},
  author={Lu, Changcheng and Chen, Zheng and Yang, Xinyu and Liu, Yuansheng and Meng, Yajie and Xu, Junlin and Zeng, Xiangxiang},
  journal={Briefings in Bioinformatics},
  year={2026}
}
```

## License & Attribution

This repository is distributed under **GNU AGPL-3.0-only** ([`docs/legal/AGPL-3.0.txt`](./docs/legal/AGPL-3.0.txt)). Portions of preprocessing and clustering utilities derive from [SpatialGlue](https://github.com/JinmiaoChenLab/SpatialGlue) (Long et al., *Nature Methods* 2024), and the initial codebase originated from [shared-private-multimodalVAE](https://github.com/kasparmartens/shared-private-multimodalVAE) (MIT License). See [`NOTICE.md`](./NOTICE.md) and [`licenses/`](./licenses/) for complete attribution details.
