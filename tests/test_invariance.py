"""Mathematical invariance and reproducibility unit tests for SpaBound."""

import numpy as np
import pytest
import torch

from spabound.losses import EdgePreservingLoss
from spabound.model import SpaBoundModel


def _make_symmetric_normalized_adj(n=64, k=6, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.random((n, 2))
    dists = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    adj = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        nbrs = np.argsort(dists[i])[1 : k + 1]
        adj[i, nbrs] = np.exp(-dists[i, nbrs])
    adj = adj + adj.T + np.eye(n, dtype=np.float32)
    deg_inv_sqrt = np.power(adj.sum(axis=1), -0.5)
    adj_norm = (deg_inv_sqrt[:, None] * adj) * deg_inv_sqrt[None, :]
    return torch.tensor(adj_norm, dtype=torch.float32)


@pytest.mark.parametrize("attn_mode", ["view_pool", "equal_avg", "per_spot"])
@pytest.mark.parametrize("fusion_mode", ["shared_mean", "shared_poe"])
@pytest.mark.parametrize("use_sparse", [False, True])
def test_spot_permutation_equivariance(attn_mode, fusion_mode, use_sparse):
    torch.manual_seed(42)
    n, d1, d2 = 64, 30, 30
    x1 = torch.randn(n, d1)
    x2 = torch.randn(n, d2)
    adjs = [_make_symmetric_normalized_adj(n, k=6, seed=i) for i in range(4)]

    model = SpaBoundModel(
        dim_in_feat_omics1=d1,
        dim_out_feat_omics1=64,
        dim_in_feat_omics2=d2,
        dim_out_feat_omics2=64,
        n_latent_shared=16,
        appnp_hidden=64,
        appnp_layers=2,
        appnp_alpha=0.25,
        attn_mode=attn_mode,
        l2_normalize_views=True,
        gamma_init=8.0,
        fusion_mode=fusion_mode,
    ).eval()

    def _fmt(mats):
        return [m.to_sparse_coo().coalesce() if use_sparse else m for m in mats]

    with torch.no_grad():
        ref = model(x1, x2, *_fmt(adjs))
        for pseed in (1, 2, 3):
            g = torch.Generator().manual_seed(pseed)
            perm = torch.randperm(n, generator=g)
            inv = perm.argsort()
            p_adjs = [m[perm][:, perm] for m in adjs]
            out = model(x1[perm], x2[perm], *_fmt(p_adjs))
            for key in ("emb_latent_omics1", "emb_latent_omics2", "emb_latent_combined"):
                diff = (ref[key] - out[key][inv]).abs().max().item()
                assert diff < 1e-5, f"Permutation equivariance violated for {key}: {diff}"


@pytest.mark.parametrize("use_sparse", [False, True])
def test_edge_loss_two_copy_scale_invariance(use_sparse):
    torch.manual_seed(7)
    n, dz = 48, 16
    z = torch.randn(n, dz)
    adj = _make_symmetric_normalized_adj(n, k=6, seed=11)

    z2 = torch.cat([z, z], dim=0)
    adj2 = torch.block_diag(adj, adj)
    if use_sparse:
        adj = adj.to_sparse_coo().coalesce()
        adj2 = adj2.to_sparse_coo().coalesce()

    loss_norm = EdgePreservingLoss(loss_type="charbonnier", epsilon=0.001, normalize=True)
    v1 = loss_norm(z, adj).item()
    v2 = loss_norm(z2, adj2).item()
    assert abs(v2 - v1) < 1e-6, f"Normalized edge loss not scale-invariant: {v1} vs {v2}"

    loss_raw = EdgePreservingLoss(loss_type="charbonnier", epsilon=0.001, normalize=False)
    r1 = loss_raw(z, adj).item()
    r2 = loss_raw(z2, adj2).item()
    assert abs((r2 / r1) - 2.0) < 1e-5


def test_dense_sparse_forward_equivalence():
    torch.manual_seed(123)
    n, d = 64, 30
    x1, x2 = torch.randn(n, d), torch.randn(n, d)
    adjs_dense = [_make_symmetric_normalized_adj(n, k=6, seed=i) for i in range(4)]
    adjs_sparse = [a.to_sparse_coo().coalesce() for a in adjs_dense]

    model = SpaBoundModel(
        dim_in_feat_omics1=d,
        dim_out_feat_omics1=64,
        dim_in_feat_omics2=d,
        dim_out_feat_omics2=64,
        n_latent_shared=16,
        appnp_hidden=64,
    ).eval()

    with torch.no_grad():
        out_d = model(x1, x2, *adjs_dense)
        out_s = model(x1, x2, *adjs_sparse)
        for key in ("emb_latent_combined", "emb_recon_omics1", "emb_recon_omics2"):
            diff = (out_d[key] - out_s[key]).abs().max().item()
            assert diff < 1e-5, f"Dense vs sparse mismatch on {key}: {diff}"
