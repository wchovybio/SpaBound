# SpaBound examples

These four clean Jupyter notebooks demonstrate paired spatial multi-omics analysis from raw `.h5ad` counts to boundary-aware graphs, shared variational embeddings, clustering, quantitative evaluation, and visualization. Benchmark data and saved outputs are not bundled.

Launch Jupyter from the repository root (`jupyter lab`), open a notebook, select your SpaBound Python environment, and execute all cells from top to bottom. For non-interactive command-line execution across all benchmarks, see `main.py` and `run.sh` in the repository root.

## Input layout

Place paired `.h5ad` files under `./data/<dataset>/` or set `SPABOUND_DATA_DIR`:

```text
data/
  hln_a1/
    adata_RNA.h5ad
    adata_ADT.h5ad
  hln_d1/
    adata_RNA.h5ad
    adata_ADT.h5ad
  mouse_brain_e18_5/
    adata_RNA.h5ad
    adata_ATAC.h5ad
  mouse_embryo/
    s1_adata_rna.h5ad
    s1_adata_atac.h5ad
```

Each pair must contain raw counts in `X`, unique matching spot IDs in the same order, and finite 2D spatial coordinates in `obsm['spatial']`. Reference annotations (`ground_truth` or `Joint_clusters`) are optional and used only for evaluation. Outputs are written under `outputs/<dataset>/` (configurable via `SPABOUND_OUTPUT_DIR`).

## Official sequencing-platform preset settings

All four notebooks use the same unified SpaBound architecture (`dim_output=160`, `appnp_hidden=128`, `K=2`, `alpha=0.25`, `n_latent_shared=32`, `attn_mode='view_pool'`, `l2_normalize_views=True`, `fusion_mode='shared_mean'`, `whiten=False`, `normalize_edge_loss=True`, `lr=2e-4`, `weight_decay=1e-4`, `kl_weight=0.005`) via `spabound.presets.get_preset(...)`:

| Setting | Mouse Embryo E13.5 (`default`) | HLN A1 & D1 (`visium_adt`) | Mouse Brain E18.5 (`misar_atac`) |
|---|---:|---:|---:|
| Spatial neighbors $k_s$ / $\beta_s$ | 6 / 0.8 | 12 / 0.8 | 6 / 0.8 |
| Candidate pool $k_c$ / feature $k_f$ / $\beta_f$ | 40 / 15 / 0.6 | 40 / 15 / 0.6 | 40 / 15 / 0.6 |
| Normalized Charbonnier $\lambda_{\mathrm{edge}}$ | 0.25 | 0.50 | 1.00 |
| `ScaleNorm` initial gain $\gamma_0$ | 8.0 | 2.0 | 8.0 |
| Modality reconstruction weights ($w_1 / w_2$) | 1.0 / 1.0 | 1.0 / 1.0 | 1.0 / 10.0 |
| Epochs | 300 | 400 | 400 |
| Target cluster count $K$ | 14 | A1: 10; D1: 11 | 14 |

Preprocessing uses seed `42`, training uses seed `2022` (five-seed benchmarks sweep `{2021, 2022, 2023, 2024, 2025}`), and `mclust` clustering uses PCA20 with R seed `2020`.
