import os
import gc
import copy
import scanpy as sc
import pandas as pd
import torch

from .preprocess import set_random_seed, adata_preprocess_hvg, adata_preprocess_align
from .train import train, extract_embedding
from .clustering import clustering, calculate_clustering_metrics


def run_continual_pipeline(sequence, patient, data_root, device, gradient_epochs, gradient_lr,
                           gradient_hidden_dims, hidden_dims, n_epochs, lr, ft_epochs, ft_lr,
                           weight_decay, aug_mode, w_recon_exp, w_contrast, w_recon_adj,
                           n_clusters=None, seed=2025, result_csv=None):
    if n_clusters is None:
        n_clusters = 5 if patient == "Br8100" else 7

    ref_hvgs = None
    prev_gat_state = None
    slice_memory = {}
    results_list = []

    print("\n" + "=" * 80)
    print(f"STARTING SEQUENCE: {patient} | Slices: {sequence}")
    print("=" * 80)

    # Stage 1: Sequential Training
    for step_idx, section_id in enumerate(sequence):
        print(f"\n---> Training Slice {step_idx + 1}/{len(sequence)}: {section_id}")
        set_random_seed(seed)

        file_fold = os.path.join(data_root, section_id)
        adata = sc.read_visium(file_fold, count_file=f"{section_id}_filtered_feature_bc_matrix.h5")
        adata.var_names_make_unique()

        ann_df = pd.read_csv(os.path.join(file_fold, f"{section_id}_truth.txt"), sep="\t", header=None, index_col=0)
        ann_df.columns = ["Ground Truth"]
        adata.obs["Ground_Truth"] = ann_df.loc[adata.obs_names, "Ground Truth"]

        if step_idx == 0:
            adata = adata_preprocess_hvg(adata, n_top_genes=3000)
            ref_hvgs = adata.var.index[adata.var["highly_variable"]].tolist()
            print(f"     [Anchor] Extracted {len(ref_hvgs)} Reference HVGs from {section_id}")
        else:
            adata = adata_preprocess_align(adata, ref_hvgs=ref_hvgs)
            print(f"     [Align] Reindexed {section_id} to Reference HVGs.")

        is_finetuning = step_idx > 0
        current_lr = ft_lr if is_finetuning else lr
        current_epochs = ft_epochs if is_finetuning else n_epochs

        set_random_seed(seed)

        adata, curr_gat_state = train(
            adata=adata, gradient_epochs=gradient_epochs, gradient_lr=gradient_lr,
            gradient_hidden_dims=gradient_hidden_dims, hidden_dims=hidden_dims,
            n_epochs=current_epochs, lr=current_lr, weight_decay=weight_decay, aug_mode=aug_mode,
            w_recon_exp=w_recon_exp, w_contrast=w_contrast, w_recon_adj=w_recon_adj, result_dir=None, device=device,
            key_added="GRACE", pretrained_gat_state=prev_gat_state, return_states=True
        )

        clustering(adata, n_clusters, radius=50, key="GRACE", method="mclust", start=0.1, end=3.0, increment=0.01, refinement=True)
        mask = ~adata.obs.isnull().any(axis=1)
        adata_clean = adata[mask, :]

        true_labels = adata_clean.obs["Ground_Truth"]
        pred_labels = adata_clean.obs["GRACE"]
        metrics_fresh = calculate_clustering_metrics(true_labels, pred_labels, adata_clean.obsm["GRACE"])

        print(f"     Fresh Train Done. ARI: {metrics_fresh['ARI']:.4f}")

        prev_gat_state = copy.deepcopy(curr_gat_state)
        slice_memory[section_id] = {"adata_aligned": adata.copy(), "fresh_ari": metrics_fresh["ARI"]}

        del adata, adata_clean
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Stage 2: Anti-Forgetting Evaluation
    print("\n---> [Evaluation] Testing catastrophic forgetting using the FINAL weights...")
    final_gat_state = prev_gat_state

    for section_id in sequence:
        mem = slice_memory[section_id]
        eval_adata = mem["adata_aligned"]
        fresh_ari = mem["fresh_ari"]

        if section_id == sequence[-1]:
            retained_ari = fresh_ari
            forgetting_drop = 0.0
            print(f"     [Check] {section_id} (Final Task) | Retained ARI directly uses Fresh ARI: {fresh_ari:.4f}")
        else:
            set_random_seed(seed)
            retained_embedding = extract_embedding(
                adata=eval_adata, gat_state=final_gat_state,
                hidden_dims=hidden_dims, aug_mode=aug_mode, device=device
            )

            eval_adata.obsm["GRACE"] = retained_embedding

            for col in ["GRACE", "mclust"]:
                if col in eval_adata.obs.columns:
                    del eval_adata.obs[col]

            clustering(eval_adata, n_clusters, radius=50, key="GRACE", method="mclust", start=0.1, end=3.0, increment=0.01, refinement=True)

            mask = ~eval_adata.obs.isnull().any(axis=1)
            clean_eval = eval_adata[mask, :]

            true_labels = clean_eval.obs["Ground_Truth"]
            pred_labels = clean_eval.obs["GRACE"]
            metrics_retained = calculate_clustering_metrics(true_labels, pred_labels, clean_eval.obsm["GRACE"])

            retained_ari = metrics_retained["ARI"]
            forgetting_drop = round(retained_ari - fresh_ari, 4)

            print(f"     [Check] {section_id} | Fresh ARI: {fresh_ari:.4f} -> Retained ARI: {retained_ari:.4f} | Drop: {forgetting_drop:.4f}")

        row = {
            "Patient": patient, "Slice_ID": section_id,
            "Sequence_Position": sequence.index(section_id) + 1,
            "ARI_Fresh": fresh_ari, "ARI_Retain": retained_ari, "Forgetting_Drop": forgetting_drop
        }
        results_list.append(row)

        if result_csv is not None:
            df_rows = pd.DataFrame([row])
            write_header = not os.path.exists(result_csv)
            df_rows.to_csv(result_csv, mode="a", index=False, header=write_header)

    return pd.DataFrame(results_list), slice_memory
