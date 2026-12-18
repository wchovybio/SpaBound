#!/usr/bin/env bash
set -euo pipefail

# Official SpaBound benchmark commands (all five labeled benchmarks + unlabeled Human GBM).
# Place paired .h5ad files under ./data/<dataset>/ (see README.md and data/README.md).
# Add `--cluster_method kmeans` or `--cluster_method leiden` if R/mclust is not installed.

## 1. Simulation (7-domain spatial RNA + ADT; preset: default)
python main.py \
  --file_fold './data/simulation' \
  --data_type 'RNA+ADT' \
  --preset 'default' \
  --n_clusters 7 \
  --pca_dims 50 \
  --seed 2022 \
  --vis_out_path 'results/simulation.png' \
  --txt_out_path 'results/simulation.txt'
python cal_metrics.py \
  --GT_path './data/simulation/adata_RNA.h5ad' \
  --our_path './results/simulation.txt' \
  --save_path './results/simulation_metrics.txt'

## 2. Human Lymph Node A1 (10x Visium RNA + ADT; preset: visium_adt)
python main.py \
  --file_fold './data/hln_a1' \
  --data_type 'RNA+ADT' \
  --preset 'visium_adt' \
  --n_clusters 10 \
  --seed 2022 \
  --vis_out_path 'results/hln_a1.png' \
  --txt_out_path 'results/hln_a1.txt'
python cal_metrics.py \
  --GT_path './data/hln_a1/adata_RNA.h5ad' \
  --gt_col 'ground_truth' \
  --our_path './results/hln_a1.txt' \
  --save_path './results/hln_a1_metrics.txt'

## 3. Human Lymph Node D1 (10x Visium RNA + ADT; preset: visium_adt)
python main.py \
  --file_fold './data/hln_d1' \
  --data_type 'RNA+ADT' \
  --preset 'visium_adt' \
  --n_clusters 11 \
  --seed 2022 \
  --vis_out_path 'results/hln_d1.png' \
  --txt_out_path 'results/hln_d1.txt'
python cal_metrics.py \
  --GT_path './data/hln_d1/adata_RNA.h5ad' \
  --gt_col 'ground_truth' \
  --our_path './results/hln_d1.txt' \
  --save_path './results/hln_d1_metrics.txt'

## 4. Mouse Brain E18.5 (MISAR-seq RNA + ATAC; preset: misar_atac)
python main.py \
  --file_fold './data/mouse_brain_e18_5' \
  --data_type 'RNA+ATAC' \
  --preset 'misar_atac' \
  --n_clusters 14 \
  --seed 2022 \
  --vis_out_path 'results/mouse_brain_e18_5.png' \
  --txt_out_path 'results/mouse_brain_e18_5.txt'
python cal_metrics.py \
  --GT_path './data/mouse_brain_e18_5/adata_RNA.h5ad' \
  --our_path './results/mouse_brain_e18_5.txt' \
  --save_path './results/mouse_brain_e18_5_metrics.txt'

## 5. Mouse Embryo E13.5 (DBiT-seq RNA + ATAC; preset: default)
python main.py \
  --file_fold './data/mouse_embryo' \
  --data_type 'RNA+ATAC' \
  --preset 'default' \
  --n_clusters 14 \
  --seed 2022 \
  --vis_out_path 'results/mouse_embryo_e13_5.png' \
  --txt_out_path 'results/mouse_embryo_e13_5.txt'
python cal_metrics.py \
  --GT_path './data/mouse_embryo/s1_adata_rna.h5ad' \
  --gt_col 'Joint_clusters' \
  --our_path './results/mouse_embryo_e13_5.txt' \
  --save_path './results/mouse_embryo_e13_5_metrics.txt'

## 6. Human Glioblastoma (10x Visium CytAssist FFPE RNA + ADT; sparse mode)
python main.py \
  --file_fold './data/human_gbm' \
  --data_type 'RNA+ADT' \
  --preset 'visium_adt' \
  --n_clusters 12 \
  --use_sparse \
  --seed 2022 \
  --vis_out_path 'results/human_gbm.png' \
  --txt_out_path 'results/human_gbm.txt' \
  --emb_out_path 'results/human_gbm_spabound.h5ad'
