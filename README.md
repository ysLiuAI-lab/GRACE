# GRACE

[![PyPI](https://img.shields.io/badge/PyPI-Coming%20Soon-blue.svg)](https://github.com/zhangmeiyi327/GRACE)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9](https://img.shields.io/badge/python-3.9-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://img.shields.io/badge/DOI-Pending-blue.svg)](https://zenodo.org/)
[![DOI](https://img.shields.io/badge/DOI-10.64898%2F2026.12.28.777211-blue)](https://doi.org/10.64898/2026.12.28.777211)

**GRACE** is a Python package containing tools for spatial domain identification in serial sections via spatial expression gradient graph and continual learning method.

## Table of Contents
- [Overview](#overview)
- [System Requirements](#system-requirements)
- [Installation Guide](#installation-guide)
- [Quick Start](#quick-start)
- [Arguments](#arguments)
- [Tutorials](#tutorials)
- [Data Availability](#data-availability)
- [Citation](#citation)
- [License](#license)

## Overview

Spatial transcriptomics (ST) enables profiling of gene expression with spatial information. Accurate identification of spatial domains with similar expression patterns or biological functions is crucial in ST analysis, which requires capturing the spatial continuity of tissue microenvironments. We propose **GRACE**, a novel spatial domain identification framework for serial sections via spatial expression GRAdient graph and Continual lEarning. GRACE integrates a three-dimensional (3D) spatial expression gradient graph to capture continuous biological variations within individual slices, while employing a sequential continual learning paradigm to enforce microenvironmental consistency across adjacent slices. This dual mechanism effectively bridges intra-slice heterogeneity and inter-slice spatial continuity. Extensive benchmarks demonstrate that GRACE achieves superior performance compared to state-of-the-art methods and exhibits strong robustness across diverse ST platforms. Biologically, GRACE identifies invasive stromal niches in breast cancer and reconstructs intercellular communication networks in colorectal cancer, revealing insights missed by previous research. By precisely modeling the spatial continuity of microenvironments, GRACE facilitates new discoveries in elucidating biological mechanisms from 3D tissue contexts.

<img width="2356" height="1804" alt="流程图修改11-01" src="https://github.com/user-attachments/assets/3c21b156-36d2-4c36-9f76-489a9bb740d7" />


## System Requirements

- **Operating System**: Linux (tested on Linux-64) or Windows 10/11.
- **Hardware**: A CUDA-enabled GPU with >= 8 GB VRAM is recommended for fast training, though CPU execution is supported.
- **Python**: 3.9 (tested on `3.9.25`).
- **R Environment**: `R 4.2.3` with `mclust 6.1.1` (required only for `mclust` downstream clustering).

GRACE is implemented in the PyTorch framework. The following packages and versions were used and verified in our experiments:

```text
python==3.9.25
torch==2.6.0+cu124
cuda==12.4
numpy==1.26.0
scipy==1.13.1
pandas==2.2.3
scikit-learn==1.6.1
anndata==0.10.9
scanpy==1.10.3
scikit-misc==0.3.1
h5py==3.13.0
igraph==0.11.8
leidenalg==0.10.2
louvain==0.8.2
umap-learn==0.5.7
POT==0.9.7.post1
matplotlib==3.9.4
seaborn==0.13.2
tqdm==4.67.1
rpy2==3.5.1
R==4.2.3
mclust==6.1.1
```

## Installation Guide

### 1. Create a Conda Environment

```bash
conda create -n grace_env python=3.9.25 -y
conda activate grace_env
```

### 2. Install PyTorch

Install PyTorch matching your local CUDA version (see the [PyTorch official guide](https://pytorch.org/get-started/locally/)). For CUDA 12.4:

```bash
pip install torch==2.6.0 torchvision==0.21.0
```

### 3. Install R and `mclust`

Install R 4.2.3 and pin `mclust` to `6.1.1` to ensure compatibility with `rpy2`:

```bash
conda install -c conda-forge r-base=4.2.3 -y
Rscript -e "install.packages('remotes', repos='https://mirrors.tuna.tsinghua.edu.cn/CRAN/'); remotes::install_version('mclust', version='6.1.1', repos='https://mirrors.tuna.tsinghua.edu.cn/CRAN/')"
```

### 4. Install GRACE from Source

```bash
git clone https://github.com/zhangmeiyi327/GRACE.git
cd GRACE
pip install -r requirements.txt
# pip install -e .
```

### 5. Install jupyter

```bash
pip install ipykernel
pip install jupyter -i https://pypi.tuna.tsinghua.edu.cn/simple
python -m ipykernel install --user --name grace_env --display-name "grace_env"
jupyter notebook
```

## Quick Start

```python
import scanpy as sc
import torch
import grace_st as grc

# 1. Initialization and Preprocessing
grc.set_random_seed(2025)
device = "cuda:0" if torch.cuda.is_available() else "cpu"

adata = sc.read_h5ad("path/to/your_spatial_data.h5ad")
adata.var_names_make_unique()
adata = grc.adata_preprocess_hvg(adata, n_top_genes=3000)

# 2. Train GRACE Model
adata = grc.train(
    adata=adata,
    gradient_epochs=2000,
    gradient_lr=0.01,
    gradient_hidden_dims=[50],
    hidden_dims=[512, 128, 30],
    n_epochs=500,
    lr=1e-4,
    weight_decay=1e-5,
    aug_mode="mild",
    w_recon_exp=10.0,
    w_contrast=0.02,
    w_recon_adj=0.8,
    result_dir="./results",
    device=device,
)

# 3. Downstream Spatial Clustering
grc.clustering(adata, n_clusters=5, radius=50, key="GRACE", method="mclust", refinement=True)

# 4. Visualization
sc.pl.spatial(adata, color=["GRACE"], title="GRACE Spatial Domains")
```

## Arguments

| Parameter | Description |
| :---: | :--- |
| `adata` | `AnnData` object containing gene expression matrix (`adata.X`) and 2D spatial coordinates (`adata.obsm['spatial']`). |
| `gradient_epochs` | Maximum training epochs for the Spatial Gradient Network (Phase 1, with early stopping). |
| `gradient_lr` | Learning rate for the Spatial Gradient Network. |
| `gradient_hidden_dims` | Hidden layer dimensions for the Spatial Gradient Network (e.g., `[50]`). |
| `hidden_dims` | Hidden layer dimensions for the GAT-AE encoder/decoder (e.g., `[512, 128, 30]`). |
| `n_epochs` | Number of training epochs for the GAT-AE network (Phase 2). |
| `lr` | Learning rate for GAT-AE training. |
| `weight_decay` | L2 regularization weight decay for the Adam optimizer. |
| `aug_mode` | Data augmentation strategy for contrastive learning: `'mild'` or `'aggressive'`. |
| `w_recon_exp` | Weight coefficient for the gene expression reconstruction loss. |
| `w_contrast` | Weight coefficient for the contrastive loss. |
| `w_recon_adj` | Weight coefficient for the adjacency matrix reconstruction loss. |
| `result_dir` | Directory path for saving outputs. |
| `device` | Computation device (e.g., `'cuda:0'` or `'cpu'`). |
| `n_clusters` | Target number of spatial domains in `clustering()`. |
| `method` | Downstream clustering method: `'mclust'`, `'leiden'`, or `'louvain'`. |
| `radius` | Number of spatial nearest neighbors used during label refinement (`refinement=True`). |
| `sequence` | Ordered list of serial slice IDs for `run_continual_pipeline()`. |
| `ft_epochs` | Number of fine-tuning epochs for subsequent slices in continual learning (e.g., `250`). |
| `ft_lr` | Fine-tuning learning rate for subsequent slices in continual learning (e.g., `5e-5`). |

## Tutorials

Step-by-step Jupyter Notebook tutorials (e.g., DLPFC, Human Breast Cancer, and multi-slice continual learning) can be found in the [`tutorials/`](./tutorials) directory.

## Data Availability

All public datasets used in this study can be downloaded from the following links:

- **10x Visium Human DLPFC**: https://research.libd.org/spatialLIBD/
- **BaristaSeq Mouse Primary Visual Cortex**: https://github.com/bm2-lab/iSTBench/tree/main/Data/BaristaSeq
- **10x Visium Human Breast Cancer**: https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-1-0
- **osmFISH Mouse Somatosensory Cortex**: http://linnarssonlab.org/osmFISH/availability/
- **MERFISH Mouse Hypothalamic**: https://datadryad.org/stash/dataset/doi:10.5061/dryad.8t8s248
- **STARmap Mouse Primary Visual Cortex**: https://figshare.com/articles/dataset/STARmap_datasets/22565209?file=40038688
- **Stereo-seq Mouse Embryo**: https://db.cngb.org/stomics/mosta/
- **Visium HD Human Colorectal Cancer**: https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-libraries-of-human-crc-v4

## Citation

**This repository contains the source code for the paper:**

[1] Meiyi Zhang, et al., **"GRACE: Spatial Domain Identification in Serial Sections via Spatial Expression Gradient Graph and Continual Learning"**, _Science Advances_ (Under Review).  
[[bioRxiv Preprint](https://www.biorxiv.org/content/10.64898/2026.12.28.777211v1)] | [[DOI: 10.64898/2026.12.28.777211](https://doi.org/10.64898/2026.12.28.777211)]

## License

This project is covered under the [**MIT License**](./LICENSE).
