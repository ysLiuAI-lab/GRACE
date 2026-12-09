import numpy as np
import torch
import torch.nn.functional as F

def permutation(feature):
    # fix_seed(FLAGS.random_seed)
    ids = np.arange(feature.shape[0])
    ids = np.random.permutation(ids)
    feature_permutated = feature[ids]

    return feature_permutated

def gene_train_transform(x, mask_prob=0.15, swap_prob=0.1, noise_prob=0.5, noise_ratio=0.1, noise_std=0.1):
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x)
        
    x_aug = x.clone()
    batch_size, n_genes = x_aug.shape

    cell_mask_idx = torch.rand(batch_size, device=x.device) < mask_prob
    num_masked_cells = cell_mask_idx.sum()
    if num_masked_cells > 0:
        gene_mask_matrix = torch.rand((num_masked_cells, n_genes), device=x.device) < mask_prob
        x_aug[cell_mask_idx] = torch.where(gene_mask_matrix, torch.tensor(0.0, device=x.device), x_aug[cell_mask_idx])

    cell_swap_idx = torch.rand(batch_size, device=x.device) < swap_prob
    num_swapped_cells = cell_swap_idx.sum()
    if num_swapped_cells > 0:
        idx1 = torch.randint(0, n_genes, (num_swapped_cells,), device=x.device)
        idx2 = torch.randint(0, n_genes, (num_swapped_cells,), device=x.device)
        val1 = x_aug[cell_swap_idx, idx1].clone()
        val2 = x_aug[cell_swap_idx, idx2].clone()
        x_aug[cell_swap_idx, idx1] = val2
        x_aug[cell_swap_idx, idx2] = val1

    cell_noise_idx = torch.rand(batch_size, device=x.device) < noise_prob
    num_noise_cells = cell_noise_idx.sum()
    if num_noise_cells > 0:
        gene_noise_mask = torch.rand((num_noise_cells, n_genes), device=x.device) < noise_ratio
        noise = torch.randn((num_noise_cells, n_genes), device=x.device) * noise_std
        x_aug[cell_noise_idx] = torch.where(gene_noise_mask, x_aug[cell_noise_idx] + noise, x_aug[cell_noise_idx])

    return x_aug

def contrastive_loss(embeddings, temperature=0.5):
    batch_size, n_views, dim = embeddings.shape
    features = embeddings.reshape(batch_size * n_views, dim)
    features = F.normalize(features, dim=1)
    
    similarity_matrix = torch.matmul(features, features.T)
    labels = torch.cat([torch.arange(batch_size) + batch_size,
                        torch.arange(batch_size)], dim=0)
    labels = labels.to(embeddings.device)
    
    mask = torch.eye(labels.shape[0], dtype=torch.bool, device=embeddings.device)
    similarity_matrix.masked_fill_(mask, -9e15)

    logits = similarity_matrix / temperature
    loss = F.cross_entropy(logits, labels)
    return loss