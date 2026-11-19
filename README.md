# GRACE
[![PyPI](https://img.shields.io/pypi/v/grace-st.svg?color=blue)](https://pypi.org/project/grace-st/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://img.shields.io/badge/DOI-Pending-blue.svg)](https://zenodo.org/)

**GRACE** is a Python package containing tools for continual spatial domain identification in serial sections via spatial expression gradient graph learning method[cite: 22].

## Table of Contents
- [Overview](#overview)
- [System Requirements](#system-requirements)
- [Installation Guide](#installation-guide)
- [Quick Start](#quick-start)
- [Data Availability](#data-availability)
- [License](#license)

## Overview

Spatial transcriptomics (ST) enables profiling of gene expression with spatial information. Accurate identification of spatial domains with similar expression patterns or biological functions is crucial in ST analysis, which requires the capture of spatial continuity of tissue microenvironment. We propose **GRACE**, a novel spatial domain identification framework for serial sections via spatial expression GRAdient graph and Continual lEarning. GRACE integrates a 3D spatial expression gradient graph to capture continuous biological variations within individual slices, while a sequential continual learning paradigm to enforce microenvironmental consistency across adjacent slices. This dual mechanism effectively bridges intra-slice heterogeneity and inter-slice spatial continuity. Extensive benchmarks demonstrate that GRACE achieves superior performance compared to state-of-the-art methods and exhibits strong robustness across diverse ST platforms. Biologically, GRACE identifies invasive stromal niches in breast cancer and reconstructs intercellular communication networks in colorectal cancer, revealing insights missed by previous research. By preciously modeling the spatial continuity of microenvironments, GRACE facilitates new discoveries in elucidating biological mechanisms from 3D tissue contexts.

<img width="1665" height="1163" alt="workflow" src="https://github.com/user-attachments/assets/6c2337ef-c8d8-4a47-86f9-ece1b0781367" />

## System Requirements

- **Operating System**: Linux (Ubuntu 18.04+) or Windows 10/11.
- **Python**: >= 3.9
- **Hardware**: A CUDA-enabled GPU with >= 8GB VRAM is recommended for fast training, though CPU execution is supported.
- **R Environment**: R >= 4.0 (Required for `mclust` downstream clustering).

## Installation Guide

We recommend creating an independent Conda environment to avoid package conflicts:

```bash
conda create -n grace_env python=3.9
conda activate grace_env
```

## Requirements

GRACE is implemented in the PyTorch framework (tested on Linux with Python 3.9). Please run GRACE on CUDA for optimal performance. The following packages are required to run everything in this repository (included are the versions we used):

```text
python==3.9.x
torch==x.x.x
cuda==xx.x
numpy==x.x.x
scanpy==x.x.x
anndata==x.x.x
pandas==x.x.x
scipy==x.x.x
scikit-learn==x.x.x
POT==x.x.x
tqdm==x.x.x
matplotlib==x.x.x
rpy2==x.x.x
R==x.x.x
mclust==x.x.x
```

## Tutorial
Step-by-step Jupyter Notebook tutorials (e.g., DLPFC, Human Breast Cancer, and multi-slice continual learning) can be found in the tutorials directory.

## Citation
This repository contains the source code for the paper:

[1] Meiyi Zhang, et al., "GRACE: Continual Spatial Domain Identification in Serial Sections via Spatial Expression Gradient Graph Learning", bioRxiv / Journal Name (2026).

[Paper Link / DOI Pending]

## Data Availability
The datasets analyzed during the current study are available in the 10X Genomics and SpatialDB repositories.

## License
This project is covered under the MIT License.
