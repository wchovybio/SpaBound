# SpaBound 1.0.0 Release Notes

## Overview

SpaBound 1.0.0 delivers the finalized, strictly permutation-equivariant, boundary-aware graph variational framework accompanying our *Briefings in Bioinformatics* manuscript, organized with both a one-command CLI workflow (`main.py`, `cal_metrics.py`, `run.sh`) and an installable Python package (`spabound`).

## Key Architectural & Engineering Improvements

- **Variance-preserving multimodal gradient attenuation (`whiten=False` default)**: Estimates continuous cross-boundary edge weights from variance-preserving scalar-scaled multimodal features rather than whitening low-variance PCA/LSI components.
- **Strictly permutation-equivariant `ScaleNormViewFusion`**: Replaces spot-order-dependent attention with per-spot $L_2$ view normalization, view-level mean pooling softmax ($\alpha_s^{(m)} + \alpha_f^{(m)} = 1$), and learnable modality gain $\gamma^{(m)}$. Verified empirically to single-precision machine epsilon ($\le 4.8\times 10^{-7}$) across all five benchmarks.
- **Clean shared variational consensus (`d_sh = 32`)**: Removes unused auxiliary/private latent branches (`d_pr = 0`), forming a clean averaged Gaussian consensus $Z_{\mathrm{shared}} = (z^{(1)} + z^{(2)}) / 2$ with symmetric spatial graph decoding and optional modality reconstruction balancing ($w_{\mathrm{rec},m}$).
- **Scale-invariant Charbonnier edge regularization & sparse `torch.spmm` support**: Normalizes the boundary-weighted Charbonnier smoothness penalty by total non-self edge weight (invariant to spot count and disjoint graph duplication) and supports linear-memory sparse COO `torch.spmm` execution scaling to 30,000+ spots (`741 MiB`).
- **Official sequencing-platform presets (`spabound/presets.py`)**: Consolidates all benchmark configurations into three clean platform presets (`default`, `visium_adt`, `misar_atac`) plus a zero-tuning `universal` preset.
- **PRAGA-style CLI & automated test suite**: Adds `main.py`, `cal_metrics.py`, `run.sh`, `Pic/framework.png`, `examples/spabound_mouse_brain_e18_5.ipynb`, and `tests/test_invariance.py` + `tests/test_cli_metrics.py`.

## Validation Summary

All automated unit tests (`pytest tests -v`) pass on CPU without requiring external benchmark datasets or R, verifying dense/sparse permutation equivariance, two-copy graph-duplication invariance of forward outputs and $\mathcal{L}_{\mathrm{edge}}$, dense-vs-sparse numerical equivalence, clean notebook compilation, and end-to-end CLI training and metric evaluation. See [REPRODUCTION.md](REPRODUCTION.md) for five-seed benchmark results.
