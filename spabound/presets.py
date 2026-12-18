"""Official sequencing-platform hyperparameter presets for SpaBound.

All presets share the exact same SpaBound architecture:
  dim_output=160, appnp_hidden=128, n_latent_shared=32, appnp_layers=2,
  appnp_alpha=0.25, learning_rate=2e-4, attn_mode='view_pool',
  l2_normalize_views=True, fusion_mode='shared_mean', whiten=False,
  normalize_edge_loss=True.
"""

PRESETS = {
    "default": {
        "description": "Default preset (Simulation 7-domain RNA+ADT and DBiT-seq RNA+ATAC Mouse Embryo E13.5)",
        "graph": {
            "n_neighbors_spatial": 6,
            "sigma_spatial": None,
            "beta_spatial": 0.8,
            "spatial_candidates_k": 40,
            "n_neighbors_feature": 15,
            "beta_feature": 0.6,
            "whiten": False,
        },
        "train": {
            "learning_rate": 2e-4,
            "weight_decay": 1e-4,
            "dim_output": 160,
            "n_latent_shared": 32,
            "kl_weight": 0.005,
            "edge_preserving_weight": 0.25,
            "appnp_hidden": 128,
            "appnp_layers": 2,
            "appnp_alpha": 0.25,
            "attn_mode": "view_pool",
            "l2_normalize_views": True,
            "gamma_init": 8.0,
            "fusion_mode": "shared_mean",
            "normalize_edge_loss": True,
            "epochs": 300,
        },
    },
    "visium_adt": {
        "description": "10x Visium spatial RNA+ADT preset (shared identically across HLN A1, HLN D1, and Human GBM)",
        "graph": {
            "n_neighbors_spatial": 12,
            "sigma_spatial": None,
            "beta_spatial": 0.8,
            "spatial_candidates_k": 40,
            "n_neighbors_feature": 15,
            "beta_feature": 0.6,
            "whiten": False,
        },
        "train": {
            "learning_rate": 2e-4,
            "weight_decay": 1e-4,
            "dim_output": 160,
            "n_latent_shared": 32,
            "kl_weight": 0.005,
            "edge_preserving_weight": 0.5,
            "appnp_hidden": 128,
            "appnp_layers": 2,
            "appnp_alpha": 0.25,
            "attn_mode": "view_pool",
            "l2_normalize_views": True,
            "gamma_init": 2.0,
            "fusion_mode": "shared_mean",
            "normalize_edge_loss": True,
            "epochs": 400,
        },
    },
    "misar_atac": {
        "description": "MISAR-seq spatial RNA+ATAC preset (Mouse Brain E18.5; shares default graph and optimizer with ATAC LSI variance balancing)",
        "graph": {
            "n_neighbors_spatial": 6,
            "sigma_spatial": None,
            "beta_spatial": 0.8,
            "spatial_candidates_k": 40,
            "n_neighbors_feature": 15,
            "beta_feature": 0.6,
            "whiten": False,
        },
        "train": {
            "learning_rate": 2e-4,
            "weight_decay": 1e-4,
            "dim_output": 160,
            "n_latent_shared": 32,
            "kl_weight": 0.005,
            "recon_weight_omics1": 1.0,
            "recon_weight_omics2": 10.0,
            "edge_preserving_weight": 1.0,
            "appnp_hidden": 128,
            "appnp_layers": 2,
            "appnp_alpha": 0.25,
            "attn_mode": "view_pool",
            "l2_normalize_views": True,
            "gamma_init": 8.0,
            "fusion_mode": "shared_mean",
            "normalize_edge_loss": True,
            "epochs": 400,
        },
    },
    "universal": {
        "description": "Single zero-tuning universal preset evaluated across all five benchmarks (Supplementary Table S2)",
        "graph": {
            "n_neighbors_spatial": 6,
            "sigma_spatial": None,
            "beta_spatial": 0.8,
            "spatial_candidates_k": 40,
            "n_neighbors_feature": 15,
            "beta_feature": 0.6,
            "whiten": False,
        },
        "train": {
            "learning_rate": 2e-4,
            "weight_decay": 1e-4,
            "dim_output": 160,
            "n_latent_shared": 32,
            "kl_weight": 0.005,
            "edge_preserving_weight": 0.5,
            "appnp_hidden": 128,
            "appnp_layers": 2,
            "appnp_alpha": 0.25,
            "attn_mode": "view_pool",
            "l2_normalize_views": False,
            "gamma_init": 1.0,
            "fusion_mode": "shared_mean",
            "normalize_edge_loss": True,
            "epochs": 300,
        },
    },
}


def get_preset(name="default"):
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available: {sorted(PRESETS)}")
    p = PRESETS[name]
    return dict(p["graph"]), dict(p["train"])
