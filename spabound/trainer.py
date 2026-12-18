"""SpaBound trainer supporting dense and sparse (torch.spmm) execution."""

import random
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .losses import EdgePreservingLoss, KLAnnealer
from .model import SpaBoundModel


class SpaBound:
    """Train SpaBound on aligned AnnData features and precomputed spatial/feature graphs."""

    def __init__(
        self,
        data,
        datatype="SPOTS",
        device=torch.device("cpu"),
        random_seed=2022,
        learning_rate=2e-4,
        weight_decay=1e-4,
        epochs=300,
        dim_output=160,
        n_latent_shared=32,
        mmvae_weight=1.0,
        reconstruction_weight=1.0,
        recon_weight_omics1=1.0,
        recon_weight_omics2=1.0,
        kl_weight=0.005,
        use_appnp=True,
        appnp_hidden=128,
        appnp_layers=2,
        appnp_alpha=0.25,
        appnp_residual=True,
        appnp_dropout=0.0,
        attn_mode="view_pool",
        l2_normalize_views=True,
        gamma_init=8.0,
        learnable_gamma=True,
        fusion_mode="shared_mean",
        use_view="both",
        single_modality=None,
        use_edge_preserving_loss=True,
        edge_preserving_weight=0.25,
        edge_preserving_type="charbonnier",
        normalize_edge_loss=True,
        kl_annealing=True,
        kl_annealing_start=0,
        kl_annealing_end=100,
        use_sparse=False,
        verbose=False,
    ):
        self.data = data.copy()
        self.datatype = datatype
        self.device = torch.device(device)
        self.random_seed = int(random_seed)
        self.verbose = verbose

        torch.manual_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.random_seed)
            torch.cuda.manual_seed_all(self.random_seed)
        np.random.seed(self.random_seed)
        random.seed(self.random_seed)

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.dim_output = dim_output
        self.n_latent_shared = n_latent_shared
        self.mmvae_weight = mmvae_weight
        self.reconstruction_weight = reconstruction_weight
        self.recon_weight_omics1 = recon_weight_omics1
        self.recon_weight_omics2 = recon_weight_omics2
        self.kl_weight = kl_weight
        self.use_appnp = use_appnp
        self.appnp_hidden = appnp_hidden
        self.appnp_layers = appnp_layers
        self.appnp_alpha = appnp_alpha
        self.appnp_residual = appnp_residual
        self.appnp_dropout = appnp_dropout
        self.attn_mode = attn_mode
        self.l2_normalize_views = l2_normalize_views
        self.gamma_init = gamma_init
        self.learnable_gamma = learnable_gamma
        self.fusion_mode = fusion_mode
        self.use_view = use_view
        self.single_modality = single_modality
        self.use_edge_preserving_loss = use_edge_preserving_loss
        self.edge_preserving_weight = edge_preserving_weight
        self.edge_preserving_type = edge_preserving_type
        self.normalize_edge_loss = normalize_edge_loss
        self.use_sparse = use_sparse

        self.kl_annealer = (
            KLAnnealer(
                start_epoch=kl_annealing_start,
                end_epoch=kl_annealing_end,
                min_weight=0.0,
                max_weight=1.0,
            )
            if kl_annealing
            else None
        )

        self.adata_omics1 = self.data["adata_omics1"]
        self.adata_omics2 = self.data["adata_omics2"]

        def _prep_adj(tensor):
            if self.use_sparse:
                if not tensor.is_sparse:
                    tensor = tensor.to_sparse_coo()
                return tensor.coalesce().to(self.device)
            if tensor.is_sparse:
                return tensor.to_dense().to(self.device)
            return tensor.to(self.device)

        self.adj_spatial_omics1 = _prep_adj(self.data["adj_spatial_omics1"])
        self.adj_spatial_omics2 = _prep_adj(self.data["adj_spatial_omics2"])
        self.adj_feature_omics1 = _prep_adj(self.data["adj_feature_omics1"])
        self.adj_feature_omics2 = _prep_adj(self.data["adj_feature_omics2"])

        self.features_omics1 = torch.FloatTensor(self.adata_omics1.obsm["feat"].copy()).to(self.device)
        self.features_omics2 = torch.FloatTensor(self.adata_omics2.obsm["feat"].copy()).to(self.device)
        self.dim_input1 = self.features_omics1.shape[1]
        self.dim_input2 = self.features_omics2.shape[1]

        self.edge_preserving_loss = (
            EdgePreservingLoss(
                loss_type=self.edge_preserving_type,
                epsilon=0.001,
                normalize=self.normalize_edge_loss,
            ).to(self.device)
            if self.use_edge_preserving_loss
            else None
        )

    def train(self):
        self.model = SpaBoundModel(
            dim_in_feat_omics1=self.dim_input1,
            dim_out_feat_omics1=self.dim_output,
            dim_in_feat_omics2=self.dim_input2,
            dim_out_feat_omics2=self.dim_output,
            n_latent_shared=self.n_latent_shared,
            use_appnp=self.use_appnp,
            appnp_hidden=self.appnp_hidden,
            appnp_layers=self.appnp_layers,
            appnp_alpha=self.appnp_alpha,
            appnp_residual=self.appnp_residual,
            dropout=self.appnp_dropout,
            attn_mode=self.attn_mode,
            l2_normalize_views=self.l2_normalize_views,
            gamma_init=self.gamma_init,
            learnable_gamma=self.learnable_gamma,
            fusion_mode=self.fusion_mode,
            use_view=self.use_view,
            single_modality=self.single_modality,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        iterator = tqdm(range(self.epochs)) if self.verbose else range(self.epochs)
        self.model.train()
        for epoch in iterator:
            self.optimizer.zero_grad()
            results = self.model(
                self.features_omics1,
                self.features_omics2,
                self.adj_spatial_omics1,
                self.adj_feature_omics1,
                self.adj_spatial_omics2,
                self.adj_feature_omics2,
            )

            if self.single_modality == "omics1":
                loss_recon = self.reconstruction_weight * self.recon_weight_omics1 * F.mse_loss(
                    self.features_omics1, results["emb_recon_omics1"]
                )
            elif self.single_modality == "omics2":
                loss_recon = self.reconstruction_weight * self.recon_weight_omics2 * F.mse_loss(
                    self.features_omics2, results["emb_recon_omics2"]
                )
            else:
                loss_recon = self.reconstruction_weight * (
                    self.recon_weight_omics1 * F.mse_loss(self.features_omics1, results["emb_recon_omics1"])
                    + self.recon_weight_omics2 * F.mse_loss(self.features_omics2, results["emb_recon_omics2"])
                )

            kl_w = self.kl_weight * (self.kl_annealer.get_weight(epoch) if self.kl_annealer is not None else 1.0)
            loss_kl = self.mmvae_weight * kl_w * results["kl_loss"]

            loss_edge = self.features_omics1.new_tensor(0.0)
            if self.use_edge_preserving_loss and self.edge_preserving_weight > 0.0:
                z_shared = results["emb_latent_combined"]
                if self.single_modality == "omics1":
                    loss_edge = self.edge_preserving_loss(z_shared, self.adj_spatial_omics1)
                elif self.single_modality == "omics2":
                    loss_edge = self.edge_preserving_loss(z_shared, self.adj_spatial_omics2)
                else:
                    loss_edge = 0.5 * (
                        self.edge_preserving_loss(z_shared, self.adj_spatial_omics1)
                        + self.edge_preserving_loss(z_shared, self.adj_spatial_omics2)
                    )

            total_loss = loss_recon + loss_kl + self.edge_preserving_weight * loss_edge
            total_loss.backward()
            self.optimizer.step()

        self.model.eval()
        with torch.no_grad():
            results = self.model(
                self.features_omics1,
                self.features_omics2,
                self.adj_spatial_omics1,
                self.adj_feature_omics1,
                self.adj_spatial_omics2,
                self.adj_feature_omics2,
            )

        emb_combined = F.normalize(results["emb_latent_combined"], p=2, eps=1e-12, dim=1)
        emb_omics1 = F.normalize(results["emb_latent_omics1"], p=2, eps=1e-12, dim=1)
        emb_omics2 = F.normalize(results["emb_latent_omics2"], p=2, eps=1e-12, dim=1)
        mmvae = results["mmvae_results"]

        return {
            "SpaBound": emb_combined.detach().cpu().numpy(),
            "MMVAE_Shared": emb_combined.detach().cpu().numpy(),
            "emb_latent_omics1": emb_omics1.detach().cpu().numpy(),
            "emb_latent_omics2": emb_omics2.detach().cpu().numpy(),
            "alpha_omics1": results["alpha_omics1"].detach().cpu().numpy(),
            "alpha_omics2": results["alpha_omics2"].detach().cpu().numpy(),
            "gamma_omics1": float(self.model.atten_omics1.gamma.item()),
            "gamma_omics2": float(self.model.atten_omics2.gamma.item()),
            "mu1": mmvae["mu1"].detach().cpu().numpy(),
            "mu2": mmvae["mu2"].detach().cpu().numpy(),
            "logvar1": mmvae["logvar1"].detach().cpu().numpy(),
            "logvar2": mmvae["logvar2"].detach().cpu().numpy(),
            "mmvae_mu1": mmvae["mu1"].detach().cpu().numpy(),
            "mmvae_mu2": mmvae["mu2"].detach().cpu().numpy(),
            "mmvae_logvar1": mmvae["logvar1"].detach().cpu().numpy(),
            "mmvae_logvar2": mmvae["logvar2"].detach().cpu().numpy(),
        }

    def get_model_info(self):
        """Return a summary dictionary of SpaBound architecture and training settings."""
        return {
            "model_type": "SpaBoundModel",
            "encoder_type": "APPNP" if self.use_appnp else "Standard GCN",
            "input_dims": [self.dim_input1, self.dim_input2],
            "output_dims": [self.dim_output, self.dim_output],
            "fusion_config": {
                "n_latent_shared": self.n_latent_shared,
                "fusion_mode": self.fusion_mode,
                "attn_mode": self.attn_mode,
                "l2_normalize_views": self.l2_normalize_views,
                "gamma_init": self.gamma_init,
                "use_view": self.use_view,
                "single_modality": self.single_modality,
            },
            "appnp_config": {
                "use_appnp": self.use_appnp,
                "hidden_dim": self.appnp_hidden if self.use_appnp else None,
                "num_layers": self.appnp_layers if self.use_appnp else None,
                "alpha": self.appnp_alpha if self.use_appnp else None,
                "residual": self.appnp_residual if self.use_appnp else None,
            },
            "boundary_aware_config": {
                "use_edge_preserving_loss": self.use_edge_preserving_loss,
                "edge_preserving_weight": self.edge_preserving_weight if self.use_edge_preserving_loss else None,
                "edge_preserving_type": self.edge_preserving_type if self.use_edge_preserving_loss else None,
                "normalize_edge_loss": self.normalize_edge_loss,
                "use_sparse": self.use_sparse,
            },
            "training_params": {
                "epochs": self.epochs,
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
            },
            "loss_weights": {
                "mmvae_weight": self.mmvae_weight,
                "reconstruction_weight": self.reconstruction_weight,
                "recon_weight_omics1": self.recon_weight_omics1,
                "recon_weight_omics2": self.recon_weight_omics2,
                "kl_weight": self.kl_weight,
            },
        }

    @staticmethod
    def extract_latent_components(data):
        """Extract shared and modality-specific representations from train() output."""
        return {
            "shared_representation": data.get("MMVAE_Shared", data.get("SpaBound")),
            "combined_fusion": data.get("SpaBound"),
            "original_omics1": data.get("emb_latent_omics1"),
            "original_omics2": data.get("emb_latent_omics2"),
        }
