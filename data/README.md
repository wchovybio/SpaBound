# Input data

This repository distributes code, scripts, and example notebooks without bundling experimental datasets.

Place paired `.h5ad` files under `data/<dataset>/` (or set `SPABOUND_DATA_DIR` for notebooks, or pass `--file_fold` / `--rna_path` / `--mod2_path` to `main.py`):

```text
data/
├── simulation/
│   ├── adata_RNA.h5ad
│   └── adata_ADT.h5ad
├── hln_a1/
│   ├── adata_RNA.h5ad
│   └── adata_ADT.h5ad
├── hln_d1/
│   ├── adata_RNA.h5ad
│   └── adata_ADT.h5ad
├── mouse_brain_e18_5/
│   ├── adata_RNA.h5ad
│   └── adata_ATAC.h5ad
├── mouse_embryo/
│   ├── s1_adata_rna.h5ad
│   └── s1_adata_atac.h5ad
└── human_gbm/
    ├── adata_RNA.h5ad
    └── adata_ADT.h5ad
```

Both AnnData files in each pair must contain identical, unique spot IDs (`obs_names`) in the same order and finite 2D coordinates in `.obsm["spatial"]`. Reference annotations in `.obs` are optional for training and used only for metric evaluation.

All data files under `data/` (except this `README.md`) are excluded by `.gitignore`.
