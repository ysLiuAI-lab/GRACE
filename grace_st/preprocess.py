import random
import numpy as np
import scanpy as sc
import torch
from scipy.sparse import coo_matrix
from scipy.spatial.distance import pdist, squareform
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
    adata_X = sc.pp.normalize_total(
        i_adata, target_sum=1, exclude_highly_expressed=True, inplace=False)['X']
    adata_X = sc.pp.scale(adata_X)
    i_adata.obsm['X_pca'] = sc.pp.pca(adata_X, n_comps=pca_n_comps)
    return i_adata

def gaussian_kernel_fusion(X, adj_spatial, gamma, normalize_adj, threshold=None):
    dist_expr = squareform(pdist(X, metric='euclidean'))
    S_expr = np.exp(-gamma * (dist_expr ** 2))
    adj = adj_spatial * S_expr
    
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

    nbrs = NearestNeighbors(n_neighbors=n_neighbors, algorithm='auto').fit(coords_3d)
    distances, indices = nbrs.kneighbors(coords_3d)

    sigma0 = np.median(distances[:, -1])
    #sigma1 = np.median(distances[:, 1:])
    #print(f"Adaptive sigma0: {sigma0:.4f} Adaptive sigma1: {sigma1:.4f}")

    weights = np.exp(- (distances ** 2) / (2 * sigma0 ** 2))

    n_cells = coords_3d.shape[0]
    row = np.repeat(np.arange(n_cells), n_neighbors)
    col = indices.flatten()
    data = weights.flatten()

    adj = coo_matrix((data, (row, col)), shape=(n_cells, n_cells))
    adj = adj.maximum(adj.T) 

    adj = adj.tolil()
    adj.setdiag(1)
    return adj.tocoo()
