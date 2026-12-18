"""SpaBound model architecture.

Key v2 architectural improvements (strictly permutation-equivariant and dead-branch-free):
- ScaleNormViewFusion: per-spot L2 unit-sphere view normalization followed by
  permutation-invariant view-level pooled attention (or equal-weight / per-spot
  ablation controls) and a learnable modality scalar gain ``gamma``.
- SharedVariationalFusion: shared-only Gaussian consensus bottleneck (no fixed
  latent mask and no unused auxiliary/private branches), supporting shared mean,
  Product-of-Experts (PoE), and matched-bottleneck deterministic controls.
- Full support for both deterministic dense adjacency tensors and sparse COO
  ``torch.spmm`` propagation for large tissue sections.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.module import Module
from torch.nn.parameter import Parameter


class APPNPEncoder(Module):
    """Approximate Personalized Propagation of Neural Predictions (APPNP) encoder."""

    def __init__(
        self,
        in_feat,
        hidden_feat,
        out_feat,
        num_layers=2,
        alpha=0.25,
        dropout=0.0,
        residual=True,
    ):
        super().__init__()
        self.in_feat = in_feat
        self.hidden_feat = hidden_feat
        self.out_feat = out_feat
        self.num_layers = num_layers
        self.alpha = alpha
        self.dropout = dropout
        self.residual = residual

        self.fc1 = nn.Linear(in_feat, hidden_feat)
        self.fc2 = nn.Linear(hidden_feat, out_feat)
        if residual and in_feat != out_feat:
            self.residual_proj = nn.Linear(in_feat, out_feat)
        else:
            self.residual_proj = nn.Identity()

        self.dropout_layer = nn.Dropout(dropout)
        self.bn1 = nn.BatchNorm1d(hidden_feat)
        self.bn2 = nn.BatchNorm1d(out_feat)
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, feat, adj):
        x = self.fc1(feat)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.dropout_layer(x)
        x = self.fc2(x)
        x = self.bn2(x)

        h = x.clone()
        for _ in range(self.num_layers):
            h_propagated = torch.spmm(adj, h) if adj.is_sparse else adj @ h
            h = (1.0 - self.alpha) * h_propagated + self.alpha * x

        if self.residual:
            h = h + self.residual_proj(feat)
        return h


class Encoder(Module):
    """Standard single-layer linear GCN encoder (ablation control)."""

    def __init__(self, in_feat, out_feat):
        super().__init__()
        self.weight = Parameter(torch.FloatTensor(in_feat, out_feat))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / np.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)

    def forward(self, feat, adj):
        x = feat @ self.weight
        return torch.spmm(adj, x) if adj.is_sparse else adj @ x


class ScaleNormViewFusion(Module):
    """Strictly permutation-equivariant scale-normalized two-view attention fusion.

    Projects each view onto the unit hypersphere per spot (when ``l2_normalize_views=True``),
    computes normalized view weights satisfying ``alpha_s + alpha_f == 1``, and rescales
    the fused representation by a learnable scalar gain ``gamma``.
    """

    def __init__(
        self,
        in_feat,
        out_feat=None,
        *,
        attn_mode="view_pool",
        l2_normalize_views=True,
        gamma_init=8.0,
        learnable_gamma=True,
    ):
        super().__init__()
        if attn_mode not in ("view_pool", "equal_avg", "per_spot"):
            raise ValueError(f"Unknown attn_mode: {attn_mode}")
        out_feat = in_feat if out_feat is None else out_feat
        self.attn_mode = attn_mode
        self.l2_normalize_views = l2_normalize_views

        if attn_mode != "equal_avg":
            self.w_omega = Parameter(torch.FloatTensor(in_feat, out_feat))
            self.u_omega = Parameter(torch.FloatTensor(out_feat, 1))
            self.reset_parameters()
        else:
            self.register_parameter("w_omega", None)
            self.register_parameter("u_omega", None)

        if learnable_gamma:
            self.gamma = Parameter(torch.tensor(float(gamma_init), dtype=torch.float32))
        else:
            self.register_buffer("gamma", torch.tensor(float(gamma_init), dtype=torch.float32))

    def reset_parameters(self):
        stdv = 1.0 / np.sqrt(self.w_omega.size(1))
        self.w_omega.data.uniform_(-stdv, stdv)
        stdv = 1.0 / np.sqrt(self.u_omega.size(0))
        self.u_omega.data.uniform_(-stdv, stdv)

    def forward(self, emb1, emb2):
        if self.l2_normalize_views:
            e1 = F.normalize(emb1, p=2, dim=1)
            e2 = F.normalize(emb2, p=2, dim=1)
        else:
            e1, e2 = emb1, emb2

        if self.attn_mode == "equal_avg":
            alpha = e1.new_tensor([[0.5], [0.5]])
            combined = 0.5 * (e1 + e2)
        elif self.attn_mode == "view_pool":
            views = torch.cat([e1.mean(dim=0, keepdim=True), e2.mean(dim=0, keepdim=True)], dim=0)
            scores = torch.matmul(torch.tanh(torch.matmul(views, self.w_omega)), self.u_omega)
            alpha = F.softmax(scores, dim=0)
            combined = alpha[0] * e1 + alpha[1] * e2
        else:
            views = torch.stack([e1, e2], dim=1)
            scores = torch.matmul(torch.tanh(torch.matmul(views, self.w_omega)), self.u_omega)
            alpha = F.softmax(scores, dim=1)
            combined = (alpha * views).sum(dim=1)

        if self.l2_normalize_views:
            combined = self.gamma * combined
        return combined, alpha


# Clean drop-in alias for downstream imports
AttentionLayer = ScaleNormViewFusion


class Decoder(Module):
    """Linear spatial graph decoder."""

    def __init__(self, in_feat, out_feat):
        super().__init__()
        self.weight = Parameter(torch.FloatTensor(in_feat, out_feat))
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1.0 / np.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)

    def forward(self, feat, adj):
        x = feat @ self.weight
        return torch.spmm(adj, x) if adj.is_sparse else adj @ x


class SharedVariationalFusion(Module):
    """Shared-only variational consensus module (no fixed masks, no dead auxiliary blocks).

    Supports:
    - ``shared_mean`` (default): two modality diagonal-Gaussian encoders averaged in the
      shared consensus bottleneck ``z_shared = (z_1 + z_2) / 2``.
    - ``shared_poe``: precision-weighted Product-of-Experts consensus with a standard
      normal prior expert.
    - ``deterministic_mean`` / ``concat_projection``: matched-bottleneck non-variational
      ablation controls.
    """

    def __init__(self, input_dim_1, input_dim_2, n_shared=32, fusion_mode="shared_mean"):
        super().__init__()
        if fusion_mode not in ("shared_mean", "shared_poe", "deterministic_mean", "concat_projection"):
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")
        self.input_dim_1 = input_dim_1
        self.input_dim_2 = input_dim_2
        self.n_shared = n_shared
        self.z_dim = n_shared
        self.n_private = 0
        self.fusion_mode = fusion_mode

        if fusion_mode in ("shared_mean", "shared_poe"):
            self.encoder_1 = nn.Linear(input_dim_1, 2 * n_shared)
            self.encoder_2 = nn.Linear(input_dim_2, 2 * n_shared)
        elif fusion_mode == "deterministic_mean":
            self.encoder_1 = nn.Linear(input_dim_1, n_shared)
            self.encoder_2 = nn.Linear(input_dim_2, n_shared)
        else:
            self.encoder_concat = nn.Linear(input_dim_1 + input_dim_2, n_shared)

    def reparameterize(self, mu, logvar):
        if self.training:
            return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return mu

    @staticmethod
    def kl_normal(mu, logvar):
        return (-0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1)).mean()

    def forward(self, emb1, emb2, single_modality=None):
        if single_modality == "omics1":
            if self.fusion_mode in ("shared_mean", "shared_poe"):
                mu1, logvar1 = self.encoder_1(emb1).chunk(2, dim=-1)
                logvar1 = logvar1.clamp(-10.0, 10.0)
                z_shared = self.reparameterize(mu1, logvar1)
                kl_loss = self.kl_normal(mu1, logvar1)
                return {
                    "shared_representation": z_shared,
                    "mu1": mu1, "logvar1": logvar1,
                    "mu2": mu1.detach(), "logvar2": logvar1.detach(),
                    "kl_loss": kl_loss,
                }
            z_shared = self.encoder_1(emb1)
            return {
                "shared_representation": z_shared,
                "mu1": z_shared, "logvar1": torch.zeros_like(z_shared),
                "mu2": z_shared, "logvar2": torch.zeros_like(z_shared),
                "kl_loss": z_shared.new_tensor(0.0),
            }

        if single_modality == "omics2":
            if self.fusion_mode in ("shared_mean", "shared_poe"):
                mu2, logvar2 = self.encoder_2(emb2).chunk(2, dim=-1)
                logvar2 = logvar2.clamp(-10.0, 10.0)
                z_shared = self.reparameterize(mu2, logvar2)
                kl_loss = self.kl_normal(mu2, logvar2)
                return {
                    "shared_representation": z_shared,
                    "mu1": mu2.detach(), "logvar1": logvar2.detach(),
                    "mu2": mu2, "logvar2": logvar2,
                    "kl_loss": kl_loss,
                }
            z_shared = self.encoder_2(emb2)
            return {
                "shared_representation": z_shared,
                "mu1": z_shared, "logvar1": torch.zeros_like(z_shared),
                "mu2": z_shared, "logvar2": torch.zeros_like(z_shared),
                "kl_loss": z_shared.new_tensor(0.0),
            }

        if self.fusion_mode == "deterministic_mean":
            z1 = self.encoder_1(emb1)
            z2 = self.encoder_2(emb2)
            z_shared = 0.5 * (z1 + z2)
            return {
                "shared_representation": z_shared,
                "mu1": z1, "logvar1": torch.zeros_like(z1),
                "mu2": z2, "logvar2": torch.zeros_like(z2),
                "kl_loss": z_shared.new_tensor(0.0),
            }

        if self.fusion_mode == "concat_projection":
            z_shared = self.encoder_concat(torch.cat([emb1, emb2], dim=1))
            return {
                "shared_representation": z_shared,
                "mu1": z_shared, "logvar1": torch.zeros_like(z_shared),
                "mu2": z_shared, "logvar2": torch.zeros_like(z_shared),
                "kl_loss": z_shared.new_tensor(0.0),
            }

        mu1, logvar1 = self.encoder_1(emb1).chunk(2, dim=-1)
        mu2, logvar2 = self.encoder_2(emb2).chunk(2, dim=-1)
        limit = 10.0 if self.fusion_mode == "shared_mean" else 6.0
        logvar1 = logvar1.clamp(-limit, limit)
        logvar2 = logvar2.clamp(-limit, limit)
        kl_experts = self.kl_normal(mu1, logvar1) + self.kl_normal(mu2, logvar2)

        if self.fusion_mode == "shared_mean":
            z1 = self.reparameterize(mu1, logvar1)
            z2 = self.reparameterize(mu2, logvar2)
            z_shared = 0.5 * (z1 + z2)
            kl_loss = kl_experts
        else:
            prec0 = torch.ones_like(logvar1)
            prec1 = torch.exp(-logvar1)
            prec2 = torch.exp(-logvar2)
            var_poe = 1.0 / (prec0 + prec1 + prec2)
            mu_poe = (mu1 * prec1 + mu2 * prec2) * var_poe
            logvar_poe = torch.log(var_poe.clamp_min(1e-8))
            z_shared = self.reparameterize(mu_poe, logvar_poe)
            kl_loss = self.kl_normal(mu_poe, logvar_poe) + 0.5 * kl_experts

        return {
            "shared_representation": z_shared,
            "mu1": mu1,
            "logvar1": logvar1,
            "mu2": mu2,
            "logvar2": logvar2,
            "kl_loss": kl_loss,
        }


# Backwards-compatible alias
MMVAEFusionModule = SharedVariationalFusion


class SpaBoundModel(Module):
    """SpaBound dual-view boundary-aware graph variational model."""

    def __init__(
        self,
        dim_in_feat_omics1,
        dim_out_feat_omics1,
        dim_in_feat_omics2,
        dim_out_feat_omics2,
        z_dim=32,
        n_latent_shared=32,
        n_latent_private=0,
        use_appnp=True,
        appnp_hidden=128,
        appnp_layers=2,
        appnp_alpha=0.25,
        appnp_residual=True,
        dropout=0.0,
        attn_mode="view_pool",
        l2_normalize_views=True,
        gamma_init=8.0,
        learnable_gamma=True,
        fusion_mode="shared_mean",
        use_view="both",
        single_modality=None,
    ):
        super().__init__()
        if use_view not in ("both", "spatial_only", "feature_only"):
            raise ValueError(f"Unknown use_view: {use_view}")
        if single_modality not in (None, "omics1", "omics2"):
            raise ValueError(f"Unknown single_modality: {single_modality}")

        self.dim_in_feat_omics1 = dim_in_feat_omics1
        self.dim_in_feat_omics2 = dim_in_feat_omics2
        self.dim_out_feat_omics1 = dim_out_feat_omics1
        self.dim_out_feat_omics2 = dim_out_feat_omics2
        self.n_latent_shared = n_latent_shared
        self.n_latent_private = 0
        self.z_dim = n_latent_shared
        self.use_appnp = use_appnp
        self.use_view = use_view
        self.single_modality = single_modality
        self.l2_normalize_views = l2_normalize_views

        if use_appnp:
            opts = dict(
                num_layers=appnp_layers,
                alpha=appnp_alpha,
                dropout=dropout,
                residual=appnp_residual,
            )
            self.encoder_omics1_spatial = APPNPEncoder(dim_in_feat_omics1, appnp_hidden, dim_out_feat_omics1, **opts)
            self.encoder_omics1_feature = APPNPEncoder(dim_in_feat_omics1, appnp_hidden, dim_out_feat_omics1, **opts)
            self.encoder_omics2_spatial = APPNPEncoder(dim_in_feat_omics2, appnp_hidden, dim_out_feat_omics2, **opts)
            self.encoder_omics2_feature = APPNPEncoder(dim_in_feat_omics2, appnp_hidden, dim_out_feat_omics2, **opts)
        else:
            self.encoder_omics1_spatial = Encoder(dim_in_feat_omics1, dim_out_feat_omics1)
            self.encoder_omics1_feature = Encoder(dim_in_feat_omics1, dim_out_feat_omics1)
            self.encoder_omics2_spatial = Encoder(dim_in_feat_omics2, dim_out_feat_omics2)
            self.encoder_omics2_feature = Encoder(dim_in_feat_omics2, dim_out_feat_omics2)

        self.atten_omics1 = ScaleNormViewFusion(
            dim_out_feat_omics1,
            dim_out_feat_omics1,
            attn_mode=attn_mode,
            l2_normalize_views=l2_normalize_views,
            gamma_init=gamma_init,
            learnable_gamma=learnable_gamma,
        )
        self.atten_omics2 = ScaleNormViewFusion(
            dim_out_feat_omics2,
            dim_out_feat_omics2,
            attn_mode=attn_mode,
            l2_normalize_views=l2_normalize_views,
            gamma_init=gamma_init,
            learnable_gamma=learnable_gamma,
        )

        self.mmvae_fusion = SharedVariationalFusion(
            input_dim_1=dim_out_feat_omics1,
            input_dim_2=dim_out_feat_omics2,
            n_shared=n_latent_shared,
            fusion_mode=fusion_mode,
        )

        self.proj_to_omics1 = nn.Linear(n_latent_shared, dim_out_feat_omics1)
        self.proj_to_omics2 = nn.Linear(n_latent_shared, dim_out_feat_omics2)
        self.decoder_omics1 = Decoder(dim_out_feat_omics1, dim_in_feat_omics1)
        self.decoder_omics2 = Decoder(dim_out_feat_omics2, dim_in_feat_omics2)

    def _encode_modality(self, feat, adj_spatial, adj_feature, enc_s, enc_f, attn):
        if self.use_view == "spatial_only":
            z_s = enc_s(feat, adj_spatial)
            if self.l2_normalize_views:
                z_s = attn.gamma * F.normalize(z_s, p=2, dim=1)
            return z_s, z_s.new_tensor([[1.0], [0.0]])
        if self.use_view == "feature_only":
            z_f = enc_f(feat, adj_feature)
            if self.l2_normalize_views:
                z_f = attn.gamma * F.normalize(z_f, p=2, dim=1)
            return z_f, z_f.new_tensor([[0.0], [1.0]])
        return attn(enc_s(feat, adj_spatial), enc_f(feat, adj_feature))

    def forward(
        self,
        features_omics1,
        features_omics2,
        adj_spatial_omics1,
        adj_feature_omics1,
        adj_spatial_omics2,
        adj_feature_omics2,
    ):
        if self.single_modality == "omics1":
            emb_latent_omics1, alpha_omics1 = self._encode_modality(
                features_omics1, adj_spatial_omics1, adj_feature_omics1,
                self.encoder_omics1_spatial, self.encoder_omics1_feature, self.atten_omics1,
            )
            emb_latent_omics2 = emb_latent_omics1
            alpha_omics2 = alpha_omics1
        elif self.single_modality == "omics2":
            emb_latent_omics2, alpha_omics2 = self._encode_modality(
                features_omics2, adj_spatial_omics2, adj_feature_omics2,
                self.encoder_omics2_spatial, self.encoder_omics2_feature, self.atten_omics2,
            )
            emb_latent_omics1 = emb_latent_omics2
            alpha_omics1 = alpha_omics2
        else:
            emb_latent_omics1, alpha_omics1 = self._encode_modality(
                features_omics1, adj_spatial_omics1, adj_feature_omics1,
                self.encoder_omics1_spatial, self.encoder_omics1_feature, self.atten_omics1,
            )
            emb_latent_omics2, alpha_omics2 = self._encode_modality(
                features_omics2, adj_spatial_omics2, adj_feature_omics2,
                self.encoder_omics2_spatial, self.encoder_omics2_feature, self.atten_omics2,
            )

        mmvae_results = self.mmvae_fusion(
            emb_latent_omics1, emb_latent_omics2, single_modality=self.single_modality
        )
        emb_latent_combined = mmvae_results["shared_representation"]

        emb_recon_omics1 = self.decoder_omics1(self.proj_to_omics1(emb_latent_combined), adj_spatial_omics1)
        emb_recon_omics2 = self.decoder_omics2(self.proj_to_omics2(emb_latent_combined), adj_spatial_omics2)

        return {
            "emb_latent_omics1": emb_latent_omics1,
            "emb_latent_omics2": emb_latent_omics2,
            "emb_latent_combined": emb_latent_combined,
            "emb_recon_omics1": emb_recon_omics1,
            "emb_recon_omics2": emb_recon_omics2,
            "alpha_omics1": alpha_omics1,
            "alpha_omics2": alpha_omics2,
            "kl_loss": mmvae_results["kl_loss"],
            "mmvae_results": mmvae_results,
        }
