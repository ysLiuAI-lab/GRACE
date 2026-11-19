import time
import tracemalloc
import copy
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .model import *
from .preprocess import *
from .augment import *
#from clustering import *

def train(adata, gradient_epochs, gradient_lr, gradient_hidden_dims, hidden_dims, n_epochs, lr, weight_decay,
          aug_mode, w_recon_exp, w_contrast, w_recon_adj, result_dir, device):

    # ==========================
    # Resource Profiling
    # ==========================
    if isinstance(device, str):
        device = torch.device(device)

    tracemalloc.start()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    if 'highly_variable' in adata.var.keys():
        adata_Vars = adata[:, adata.var['highly_variable']]
        print("Using highly variable genes.")
    else:
        adata_Vars = adata
        print("Highly variable genes not found. Using all genes.")

    exp_np = adata_Vars.X.A if hasattr(adata_Vars.X, 'A') else adata_Vars.X
    exp_tensor = torch.tensor(exp_np, dtype=torch.float32, device=device)

    spatial_coords = adata.obsm['spatial']
    spatial_tensor = torch.tensor(spatial_coords, dtype=torch.float32, device=device)
    
    spatial_mean = spatial_tensor.mean(dim=0)
    spatial_std = spatial_tensor.std(dim=0)
    spatial_tensor_norm = (spatial_tensor - spatial_mean) / spatial_std

    # ==========================================
    # Phase 1: Train Spatial Gradient Network
    # ==========================================
    print("\n[Phase 1] Learning Spatial Gradient...")
    
    gradient_model = SpatialGradientNetwork(
        n_genes=exp_tensor.shape[1],
        hidden_dims_spatial=gradient_hidden_dims,
        hidden_dims_exp=gradient_hidden_dims
    ).to(device)
    gradient_optimizer = torch.optim.Adam(gradient_model.parameters(), lr=gradient_lr)

    best_gradient_loss = float('inf')
    patience = 50 
    patience_counter = 0
    best_model_state = None
    gradient_losses_history = []
    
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
        gradient_losses_history.append(current_loss)

        if current_loss < best_gradient_loss:
            best_gradient_loss = current_loss
            patience_counter = 0
            best_model_state = copy.deepcopy(gradient_model.state_dict())
        else:
            patience_counter += 1

        if patience_counter >= patience:
            tqdm.write(f"\n[Phase 1] Early stopping triggered at epoch {epoch}. Best Loss: {best_gradient_loss:.6f}")
            break
        gradient_bar.set_postfix({'Gradient_Loss': f"{current_loss:.4f}", 'Patience': f"{patience_counter}/{patience}"})
    
    t_phase1_end = time.time()
    time_phase1 = t_phase1_end - t_phase1_start
    
    if best_model_state is not None:
        gradient_model.load_state_dict(best_model_state)

    gradient_model.eval()
    with torch.no_grad():
        learned_gradient, recon_expr_final = gradient_model(spatial_tensor_norm)
        learned_gradient_np = learned_gradient.cpu().numpy()
        adata.obs['exp_gradient'] = learned_gradient_np.flatten()

    # ==========================================
    # Phase 2: Graph Construction
    # ==========================================
    print("\n[Phase 2] Constructing Graph (SNN)...")
    
    gradient_adj_coo = construct_gradient_snn(spatial_coords, learned_gradient_np, n_neighbors=6)
    SNN_final_tensor = torch.tensor(gradient_adj_coo.toarray(), dtype=torch.float32, device=device)

    adj_fused = gaussian_kernel_fusion(
        X=exp_tensor.cpu().numpy() if exp_tensor.is_cuda else exp_tensor.numpy(),
        adj_spatial=gradient_adj_coo.toarray(),
        gamma=1, normalize_adj=True, threshold=None
    )
    adj_fused_tensor = torch.tensor(adj_fused, dtype=torch.float32, device=device)
    print("Graph construction complete. Final Adj shape:", adj_fused_tensor.shape)

    # ==========================================
    # Phase 3: Train GAT-AE Network
    # ==========================================
    print("\n[Phase 3] Training GRACE Network...")
    
    input_dim = exp_tensor.shape[1]
    model_dims = [input_dim] + hidden_dims
    model = GRACE(input_dim, model_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    t_phase3_start = time.time()

    with tqdm(range(n_epochs), desc="GRACE Training", unit="epoch") as tepochs:
        for epoch in tepochs:
            optimizer.zero_grad()

            if aug_mode == 'aggressive':
                exp_aug_tensor = permutation(exp_tensor)
            elif aug_mode == 'mild':
                exp_aug_tensor = gene_train_transform(exp_tensor)
            else:
                raise ValueError("Unknown aug_mode! Choose 'mild' or 'aggressive'")
            
            h1 = model.encoder(exp_tensor, SNN_final_tensor)
            h2 = model.encoder(exp_aug_tensor, SNN_final_tensor)

            embeddings = torch.stack([h1, h2], dim=1)  
            contrast_loss_value = contrastive_loss(embeddings, temperature=0.5)
            contrast_loss_value = contrastive_loss(embeddings, temperature=0.5)
            
            aggregated_embedding = torch.mean(embeddings, dim=1) 
            recon_x_aggregated, recon_adj_aggregated = model.decoder(aggregated_embedding, SNN_final_tensor)

            recon_loss = F.mse_loss(recon_x_aggregated, exp_tensor)
            adj_loss = F.mse_loss(recon_adj_aggregated, adj_fused_tensor)

            total_loss = w_recon_exp * recon_loss + w_contrast * contrast_loss_value + w_recon_adj * adj_loss

            total_loss.backward()
            optimizer.step()

            current_losses = {
                'total': total_loss.item(),
                'recon': recon_loss.item(),
                'contrast': contrast_loss_value.item(),
                'adj': adj_loss.item(),
            }
            #losses_history.append(current_losses)
            
            tepochs.set_postfix({
                'Total': f"{total_loss.item():.4f}",
                'Recon': f"{recon_loss.item():.4f}",
                'Contrast': f"{contrast_loss_value.item():.4f}",
                'Adj': f"{adj_loss.item():.4f}"
            })

    t_phase3_end = time.time()
    time_phase3 = t_phase3_end - t_phase3_start
    train_time = time_phase1 + time_phase3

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

    adata.obsm["GRACE"] = latent_representation
    
    
    # ==========================================
    # Resource Statistics
    # ==========================================
    if device.type == 'cuda':
        peak_gpu_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    else:
        peak_gpu_mb = 0.0

    _, peak_cpu_memory = tracemalloc.get_traced_memory()
    peak_cpu_mb = peak_cpu_memory / (1024 ** 2)
    tracemalloc.stop()

    print("\n================ Resource Profiling ================")
    print(f"Total Training Time       : {train_time:.2f} seconds")
    print(f"Peak GPU Memory Allocated : {peak_gpu_mb:.2f} MB")
    print(f"Peak CPU Memory Allocated : {peak_cpu_mb:.2f} MB")
    print("====================================================\n")

    # os.makedirs(result_dir, exist_ok=True)
    # adata.write_h5ad(os.path.join(result_dir, "adata_with_embeddings.h5ad"))

    # 保存模型权重
    #model_save_path = os.path.join(result_dir, "model.pth")
    #torch.save(model.state_dict(), model_save_path)
    #print(f"Model weights saved to {model_save_path}")
    
    return adata
