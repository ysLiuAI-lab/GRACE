import time
import tracemalloc
import copy
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .model import GRACE, SpatialGradientNetwork
from .preprocess import construct_gradient_snn, gaussian_kernel_fusion
from .augment import permutation, gene_train_transform, contrastive_loss


def train(adata, gradient_epochs, gradient_lr, gradient_hidden_dims, hidden_dims, n_epochs, lr, weight_decay,
          aug_mode, w_recon_exp, w_contrast, w_recon_adj, result_dir, device,
          key_added="GRACE", pretrained_gat_state=None, return_states=False):
    if isinstance(device, str):
        device = torch.device(device)

    tracemalloc.start()
    if device.type == "cuda":
        torch.cuda.init()
        if device.index is None:
            device = torch.device(f"cuda:{torch.cuda.current_device()}")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    if "highly_variable" in adata.var.keys():
        adata_Vars = adata[:, adata.var["highly_variable"]]
        print("Using highly variable genes.")
    else:
        adata_Vars = adata
        print("Highly variable genes not found. Using all genes.")

    exp_np = np.asarray(adata_Vars.X.toarray() if hasattr(adata_Vars.X, "toarray") else adata_Vars.X, dtype=np.float32)
    exp_tensor = torch.tensor(exp_np, dtype=torch.float32, device=device)

    spatial_coords = adata.obsm["spatial"]
    spatial_tensor = torch.tensor(spatial_coords, dtype=torch.float32, device=device)

    spatial_mean = spatial_tensor.mean(dim=0)
    spatial_std = spatial_tensor.std(dim=0)
    spatial_tensor_norm = (spatial_tensor - spatial_mean) / spatial_std

    # ==========================================
    # Phase 1: Train Spatial Gradient Network
    # ==========================================
    print("\n[Phase 1] Learning Spatial Gradient...")

    gradient_model = SpatialGradientNetwork(
        n_genes=exp_tensor.shape[1], hidden_dims_spatial=gradient_hidden_dims, hidden_dims_exp=gradient_hidden_dims
    ).to(device)
    gradient_optimizer = torch.optim.Adam(gradient_model.parameters(), lr=gradient_lr)

    best_gradient_loss = float("inf")
    patience = 50
    patience_counter = 0
    best_model_state = None

    t_phase1_start = time.time()

    gradient_bar = tqdm(range(gradient_epochs), desc="Spatial Gradient", unit="epoch")
    for epoch in gradient_bar:
        gradient_model.train()
        gradient_optimizer.zero_grad()
        exp_gradient, recon_expr = gradient_model(spatial_tensor_norm)

        loss_gradient = F.mse_loss(recon_expr, exp_tensor)
        loss_gradient.backward()
        gradient_optimizer.step()

        current_loss = loss_gradient.item()
        if current_loss < best_gradient_loss:
            best_gradient_loss = current_loss
            patience_counter = 0
            best_model_state = copy.deepcopy(gradient_model.state_dict())
        else:
            patience_counter += 1

        if patience_counter >= patience:
            tqdm.write(f"\n[Phase 1] Early stopping triggered at epoch {epoch}. Best Loss: {best_gradient_loss:.6f}")
            break
        gradient_bar.set_postfix({"Gradient_Loss": f"{current_loss:.4f}", "Patience": f"{patience_counter}/{patience}"})

    time_phase1 = time.time() - t_phase1_start

    if best_model_state is not None:
        gradient_model.load_state_dict(best_model_state)

    gradient_model.eval()
    with torch.no_grad():
        learned_gradient, _ = gradient_model(spatial_tensor_norm)
        learned_gradient_np = learned_gradient.cpu().numpy()
        adata.obs["exp_gradient"] = learned_gradient_np.flatten()

    # ==========================================
    # Graph Construction (SNN)
    # ==========================================
    print("Constructing Graph (SNN)...")

    gradient_adj_coo = construct_gradient_snn(spatial_coords, learned_gradient_np, n_neighbors=6)
    snn_np = gradient_adj_coo.toarray()
    SNN_final_tensor = torch.tensor(snn_np, dtype=torch.float32, device=device)

    adj_fused = gaussian_kernel_fusion(X=exp_np, adj_spatial=snn_np, gamma=1, normalize_adj=True, threshold=None)
    adj_fused_tensor = torch.tensor(adj_fused, dtype=torch.float32, device=device)
    print(f"Graph construction complete. Final Adj shape:", adj_fused_tensor.shape)

    # ==========================================
    # Phase 2: Train GAT-AE Network
    # ==========================================
    print("\n[Phase 2] Training GRACE Network...")

    input_dim = exp_tensor.shape[1]
    model_dims = [input_dim] + hidden_dims
    model = GRACE(input_dim, model_dims).to(device)

    if pretrained_gat_state is not None:
        model.load_state_dict(pretrained_gat_state)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    t_phase2_start = time.time()

    with tqdm(range(n_epochs), desc="GRACE Training", unit="epoch") as tepochs:
        for epoch in tepochs:
            optimizer.zero_grad()

            if aug_mode == "aggressive":
                exp_aug_tensor = permutation(exp_tensor)
            elif aug_mode == "mild":
                exp_aug_tensor = gene_train_transform(exp_tensor)
            else:
                raise ValueError("Unknown aug_mode! Choose 'mild' or 'aggressive'")

            h1 = model.encoder(exp_tensor, SNN_final_tensor)
            h2 = model.encoder(exp_aug_tensor, SNN_final_tensor)

            embeddings = torch.stack([h1, h2], dim=1)
            contrast_loss_value = contrastive_loss(embeddings, temperature=0.5)

            aggregated_embedding = torch.mean(embeddings, dim=1)
            recon_x_aggregated, recon_adj_aggregated = model.decoder(aggregated_embedding, SNN_final_tensor)

            recon_loss = F.mse_loss(recon_x_aggregated, exp_tensor)
            adj_loss = F.mse_loss(recon_adj_aggregated, adj_fused_tensor)

            total_loss = w_recon_exp * recon_loss + w_contrast * contrast_loss_value + w_recon_adj * adj_loss
            total_loss.backward()
            optimizer.step()

            tepochs.set_postfix({
                "Total": f"{total_loss.item():.4f}", "Recon": f"{recon_loss.item():.4f}",
                "Contrast": f"{contrast_loss_value.item():.4f}", "Adj": f"{adj_loss.item():.4f}"
            })

    time_phase2 = time.time() - t_phase2_start
    train_time = time_phase1 + time_phase2

    # ==========================================
    # Evaluation & Extraction
    # ==========================================
    model.eval()
    with torch.no_grad():
        latent_representations = []
        for input_tensor in [exp_tensor, exp_aug_tensor]:
            h = model.encoder(input_tensor, SNN_final_tensor)
            latent_representations.append(h.cpu())

        latent_representation = torch.mean(torch.stack(latent_representations), dim=0)
        latent_representation = latent_representation.detach().cpu().numpy()

    adata.obsm[key_added] = latent_representation

    peak_gpu_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    _, peak_cpu_memory = tracemalloc.get_traced_memory()
    peak_cpu_mb = peak_cpu_memory / (1024 ** 2)
    tracemalloc.stop()

    print("\n================ Resource Profiling ================")
    print(f"Total Training Time       : {train_time:.2f} seconds")
    print(f"Peak GPU Memory Allocated : {peak_gpu_mb:.2f} MB")
    print(f"Peak CPU Memory Allocated : {peak_cpu_mb:.2f} MB")
    print("====================================================\n")

    if return_states:
        gat_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return adata, gat_state

    return adata


def extract_embedding(adata, gat_state, hidden_dims, aug_mode, device, n_neighbors=6):
    if isinstance(device, str):
        device = torch.device(device)

    if "exp_gradient" not in adata.obs.keys():
        raise ValueError("Missing 'exp_gradient' in adata.obs. Please train Phase 1 first.")

    if "highly_variable" in adata.var.keys():
        adata_Vars = adata[:, adata.var["highly_variable"]]
    else:
        adata_Vars = adata

    exp_np = np.asarray(adata_Vars.X.toarray() if hasattr(adata_Vars.X, "toarray") else adata_Vars.X, dtype=np.float32)
    exp_tensor = torch.tensor(exp_np, dtype=torch.float32, device=device)

    spatial_coords = adata.obsm["spatial"]
    learned_gradient_np = adata.obs["exp_gradient"].to_numpy(dtype=np.float32).reshape(-1, 1)
    gradient_adj_coo = construct_gradient_snn(spatial_coords, learned_gradient_np, n_neighbors=n_neighbors)
    SNN_final_tensor = torch.tensor(gradient_adj_coo.toarray(), dtype=torch.float32, device=device)

    input_dim = exp_tensor.shape[1]
    model_dims = [input_dim] + hidden_dims
    model = GRACE(input_dim, model_dims).to(device)
    model.load_state_dict(gat_state)
    model.eval()

    with torch.no_grad():
        if aug_mode == "aggressive":
            exp_aug_tensor = permutation(exp_tensor)
        elif aug_mode == "mild":
            exp_aug_tensor = gene_train_transform(exp_tensor)
        else:
            raise ValueError("Unknown aug_mode! Choose 'mild' or 'aggressive'")

        h1 = model.encoder(exp_tensor, SNN_final_tensor)
        h2 = model.encoder(exp_aug_tensor, SNN_final_tensor)
        latent_representation = torch.mean(torch.stack([h1.cpu(), h2.cpu()]), dim=0).numpy()

    return latent_representation