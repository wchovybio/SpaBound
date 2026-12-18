# Reorganized from spatialVAE/utils.py; see the repository license and attribution notices.
import numpy as np
import scanpy as sc
import pandas as pd
import seaborn as sns
from .preprocessing import pca
import matplotlib.pyplot as plt

def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='emb_pca', random_seed=2020):
    """\
    Clustering using the mclust algorithm.
    The parameters are the same as those in the R package mclust.
    """

    np.random.seed(random_seed)
    import rpy2.robjects as robjects
    robjects.r.library("mclust")

    r_random_seed = robjects.r['set.seed']
    r_random_seed(random_seed)
    # ---- build clean R matrix ----
    import rpy2.robjects as ro

    X = adata.obsm[used_obsm]
    if isinstance(X, pd.DataFrame):
        X = X.values
    X = np.asarray(X, dtype=np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    x_vec = ro.FloatVector(X.flatten(order="F"))
    rX = ro.r["matrix"](x_vec, nrow=X.shape[0], ncol=X.shape[1])

    # ---- call mclust with named args in R wrapper ----
    mclust_fun = ro.r("""
    function(x, G, model){
    suppressPackageStartupMessages(library(mclust))
    Mclust(data=x, G=G, modelNames=model)
    }
    """)
    res = mclust_fun(rX, num_cluster, modelNames)

    mclust_res = np.asarray(res.rx2("classification"))

    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int')
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')
    return adata

def clustering(
    adata,
    n_clusters=7,
    key='emb',
    add_key='SpaBound',
    method='mclust',
    start=0.1,
    end=3.0,
    increment=0.01,
    use_pca=False,
    n_comps=20,
    random_seed=2020,
):
    """\
    Spatial clustering based on the learned latent representation.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object containing the learned embedding in ``adata.obsm[key]``.
    n_clusters : int, optional
        Number of target clusters. The default is 7.
    key : str, optional
        Key of the input representation in ``adata.obsm``. The default is ``'emb'``.
    add_key : str, optional
        Column name under ``adata.obs`` to store cluster labels. The default is ``'SpaBound'``.
    method : str, optional
        Clustering backend: ``'mclust'``, ``'kmeans'``, ``'leiden'``, or ``'louvain'``.
    start, end, increment : float
        Resolution search range for ``'leiden'`` or ``'louvain'``.
    use_pca : bool, optional
        Whether to apply PCA before clustering.
    n_comps : int, optional
        Number of PCA components when ``use_pca=True``.
    random_seed : int, optional
        Random seed for ``mclust`` or ``kmeans``. The default is 2020.
    """
    rep_key = key
    if use_pca:
        rep_key = key + '_pca'
        eff_comps = min(int(n_comps), adata.obsm[key].shape[1], max(1, adata.n_obs - 1))
        adata.obsm[rep_key] = pca(adata, use_reps=key, n_comps=eff_comps)

    if method == 'mclust':
        adata = mclust_R(
            adata,
            used_obsm=rep_key,
            num_cluster=n_clusters,
            random_seed=random_seed,
        )
        adata.obs[add_key] = adata.obs['mclust']
    elif method == 'kmeans':
        from sklearn.cluster import KMeans

        X = np.asarray(adata.obsm[rep_key], dtype=np.float64)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        km = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_seed)
        labels = km.fit_predict(X) + 1
        adata.obs['kmeans'] = pd.Categorical(labels.astype(int))
        adata.obs[add_key] = adata.obs['kmeans']
    elif method == 'leiden':
        res = search_res(
            adata,
            n_clusters,
            use_rep=rep_key,
            method=method,
            start=start,
            end=end,
            increment=increment,
        )
        sc.tl.leiden(adata, random_state=0, resolution=res)
        adata.obs[add_key] = adata.obs['leiden']
    elif method == 'louvain':
        res = search_res(
            adata,
            n_clusters,
            use_rep=rep_key,
            method=method,
            start=start,
            end=end,
            increment=increment,
        )
        sc.tl.louvain(adata, random_state=0, resolution=res)
        adata.obs[add_key] = adata.obs['louvain']
    else:
        raise ValueError(
            f"Unsupported clustering method '{method}'. Choose from 'mclust', 'kmeans', 'leiden', or 'louvain'."
        )

def search_res(adata, n_clusters, method='leiden', use_rep='emb', start=0.1, end=3.0, increment=0.01):
    '''\
    Searching corresponding resolution according to given cluster number

    Parameters
    ----------
    adata : anndata
        AnnData object of spatial data.
    n_clusters : int
        Targetting number of clusters.
    method : string
        Tool for clustering. Supported tools include 'leiden' and 'louvain'. The default is 'leiden'.
    use_rep : string
        The indicated representation for clustering.
    start : float
        The start value for searching.
    end : float
        The end value for searching.
    increment : float
        The step size to increase.

    Returns
    -------
    res : float
        Resolution.

    '''
    print('Searching resolution...')
    label = 0
    sc.pp.neighbors(adata, n_neighbors=50, use_rep=use_rep)
    for res in sorted(list(np.arange(start, end, increment)), reverse=True):
        if method == 'leiden':
           sc.tl.leiden(adata, random_state=0, resolution=res)
           count_unique = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
           print('resolution={}, cluster number={}'.format(res, count_unique))
        elif method == 'louvain':
           sc.tl.louvain(adata, random_state=0, resolution=res)
           count_unique = len(pd.DataFrame(adata.obs['louvain']).louvain.unique())
           print('resolution={}, cluster number={}'.format(res, count_unique))
        if count_unique == n_clusters:
            label = 1
            break

    assert label==1, "Resolution is not found. Please try bigger range or smaller step!."

    return res

def plot_weight_value(alpha, label, modality1='mRNA', modality2='protein'):
  """\
  Plotting weight values

  """
  import pandas as pd

  df = pd.DataFrame(columns=[modality1, modality2, 'label'])
  df[modality1], df[modality2] = alpha[:, 0], alpha[:, 1]
  df['label'] = label
  df = df.set_index('label').stack().reset_index()
  df.columns = ['label_SpaBound', 'Modality', 'Weight value']
  ax = sns.violinplot(data=df, x='label_SpaBound', y='Weight value', hue="Modality",
                split=True, inner="quart", linewidth=1)
  ax.set_title(modality1 + ' vs ' + modality2)

  plt.tight_layout(w_pad=0.05)
  plt.show()
