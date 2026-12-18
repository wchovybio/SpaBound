# SpaBound Benchmark Reproduction Guide

## Verified Five-Seed Benchmark Results

All benchmarks were evaluated under a unified protocol across five independent training seeds (`{2021, 2022, 2023, 2024, 2025}`), fresh nonnegative count preprocessing (`seed=42`), and unified `PCA20 + R mclust EEE (seed=2020)` clustering on an NVIDIA GeForce RTX 4070 Ti SUPER GPU (Python 3.11.3, PyTorch 2.1.0, CUDA 12.1, R 4.4.1, `mclust` 6.1.2).

| Dataset | Preset | Spots | Domains | NMI (%) | AMI (%) | ARI (%) | FMI (%) | Compl. (%) | bARI | Leak. | Int. | Bal. |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Simulation (7 domains) | `default` | 1,296 | 7 | 99.18 ± 0.16 | 99.17 ± 0.17 | 99.42 ± 0.12 | 99.51 ± 0.10 | 99.13 ± 0.17 | — | — | — | — |
| Human Lymph Node A1 | `visium_adt` | 3,484 | 10 | 39.59 ± 1.04 | 39.20 ± 1.04 | 27.53 ± 1.54 | 41.58 ± 1.49 | 35.93 ± 1.26 | 0.247 | 0.402 | 0.646 | 0.622 |
| Human Lymph Node D1 | `visium_adt` | 3,359 | 11 | 36.27 ± 0.48 | 35.75 ± 0.49 | 23.24 ± 2.19 | 38.83 ± 2.20 | 32.20 ± 0.42 | 0.220 | 0.476 | 0.654 | 0.589 |
| Mouse Brain E18.5 | `misar_atac` | 2,129 | 14 | 64.80 ± 0.50 | 64.15 ± 0.51 | 56.91 ± 2.42 | 63.48 ± 2.08 | 61.55 ± 0.75 | 0.250 | 0.442 | 0.854 | 0.706 |
| Mouse Embryo E13.5 | `default` | 2,186 | 14 | 59.32 ± 1.03 | 58.61 ± 1.06 | 42.18 ± 2.14 | 48.69 ± 1.64 | 59.26 ± 0.60 | 0.281 | 0.425 | 0.835 | 0.705 |
| **5-Dataset Mean** | — | — | — | **59.83** | **59.38** | **49.86** | **58.42** | **57.61** | — | — | — | — |
| **4-Real-Tissue Mean** | — | — | — | **50.00** | **49.43** | **37.46** | **48.14** | **47.23** | **0.250** | **0.436** | **0.747** | **0.655** |

## Sparse `torch.spmm` Scalability & Runtime

- **Mouse Embryo E13.5 (2,186 spots, end-to-end load -> cluster)**: dense `13.61 ± 0.21 s` (`215.8 MiB` peak GPU); sparse `17.66 ± 0.38 s` (`118.6 MiB` peak GPU), with numerically identical five-seed accuracy (`ARI 42.18 ± 2.15%`).
- **Large-tissue scaling (`--use_sparse`, 100 epochs)**: `190 MiB` at 5,000 spots, `302 MiB` at 10,000 spots (`6.0x` lower than dense `1,819 MiB`), and `741 MiB` (`4.97 s`) at 30,000 spots.
- **Human Glioblastoma Visium CytAssist FFPE (5,756 spots, `visium_adt`, `--use_sparse`, $K=12$)**: `2.69 s` graph construction + `6.89 s` training (`215.3 MiB` GPU), `PAS = 0.0914`, `Top-20 TF eta^2 = 0.619`.

## Reproducing via CLI

Place paired `.h5ad` datasets under `./data/<dataset>/` (see [`data/README.md`](../data/README.md)) and run:

```bash
bash run.sh
```

To reproduce a five-seed sweep on any dataset, loop `--seed` over `2021 2022 2023 2024 2025` with `main.py` and evaluate each output with `cal_metrics.py`.

## Automated Invariance Verification

```bash
pytest tests -v
```

Verifies dense and sparse spot-permutation equivariance (empirically $\le 4.8 \times 10^{-7}$ across all five benchmark graphs), two-copy graph-duplication scale invariance of representations and $\mathcal{L}_{\mathrm{edge}}$, dense-vs-sparse forward equivalence, clean notebook syntax, and end-to-end CLI/metric execution.
