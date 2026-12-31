import random
import numpy as np
import scanpy as sc
import torch
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import coo_matrix
from sklearn.neighbors import NearestNeighbors


def set_random_seed(seed=2025):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def adata_preprocess_hvg(adata, n_top_genes):
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=n_top_genes)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata


def adata_preprocess_pca(i_adata, min_cells=3, pca_n_comps=300):
    sc.pp.filter_genes(i_adata, min_cells=min_cells)
    adata_X = sc.pp.normalize_total(i_adata, target_sum=1, exclude_highly_expressed=True, inplace=False)["X"]
    adata_X = sc.pp.scale(adata_X)
    i_adata.obsm["X_pca"] = sc.pp.pca(adata_X, n_comps=pca_n_comps)
    return i_adata


def gaussian_kernel_fusion(X, adj_spatial, gamma, normalize_adj, threshold=None):
    rows, cols = np.nonzero(adj_spatial)
    X64 = np.ascontiguousarray(X, dtype=np.float64)

    sq_dist = np.empty(len(rows), dtype=np.float64)
    chunk_size = 4096
    for start in range(0, len(rows), chunk_size):
        end = start + chunk_size
        diff = X64[rows[start:end]] - X64[cols[start:end]]
        sq_dist[start:end] = np.einsum("ij,ij->i", diff, diff)

    adj = np.zeros_like(adj_spatial, dtype=np.float64)
    adj[rows, cols] = adj_spatial[rows, cols] * np.exp(-gamma * sq_dist)

    if normalize_adj:
        row_sum = adj.sum(axis=1, keepdims=True) + 1e-8
        adj = adj / row_sum
    if threshold is not None:
        adj = np.where(adj >= threshold, adj, 0.0)
    return adj


def construct_gradient_snn(spatial_coords, exp_gradient, n_neighbors=6):
    x_y = spatial_coords
    gradient = exp_gradient.reshape(-1, 1)

    scale_factor = max(np.std(x_y[:, 0]), np.std(x_y[:, 1]))
    gradient_std = np.std(gradient) if np.std(gradient) > 1e-6 else 1.0
    gradient_scaled = ((gradient - np.mean(gradient)) / gradient_std) * scale_factor

    coords_3d = np.hstack([x_y, gradient_scaled])

    nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm="auto").fit(coords_3d)
    distances, indices = nbrs.kneighbors(coords_3d)

    sigma0 = np.median(distances[:, -1])
    weights = np.exp(-(distances ** 2) / (2 * sigma0 ** 2))

    n_cells = coords_3d.shape[0]
    row = np.repeat(np.arange(n_cells), n_neighbors)
    col = indices.flatten()
    data = weights.flatten()

    adj = coo_matrix((data, (row, col)), shape=(n_cells, n_cells))
    adj = adj.maximum(adj.T)

    adj = adj.tolil()
    adj.setdiag(1)
    return adj.tocoo()


def adata_preprocess_align(adata, ref_hvgs, target_sum=1e4, do_normalize=True):
    adata = adata.copy()
    if do_normalize:
        sc.pp.normalize_total(adata, target_sum=target_sum)
        sc.pp.log1p(adata)

    expr_matrix = adata.X.toarray() if sp.issparse(adata.X) else adata.X
    df_expr = pd.DataFrame(expr_matrix, index=adata.obs_names, columns=adata.var_names)
    df_expr = df_expr.reindex(columns=ref_hvgs, fill_value=0.0)

    adata_aligned = sc.AnnData(
        X=df_expr.values, obs=adata.obs.copy(), var=pd.DataFrame(index=ref_hvgs),
        obsm=adata.obsm.copy(), uns=adata.uns.copy()
    )
    adata_aligned.var["highly_variable"] = True
    return adata_aligned
