# GRACE
[![PyPI](https://img.shields.io/pypi/v/grace-st.svg?color=blue)](https://pypi.org/project/grace-st/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![DOI](https://img.shields.io/badge/DOI-Pending-blue.svg)](https://zenodo.org/)

**GRACE** is a Python package containing tools for continual spatial domain identification in serial sections via spatial expression gradient graph learning method[cite: 22].

## Table of Contents
- [Overview](#overview)
- [System Requirements](#system-requireme<img width="1665" height="1163" alt="workflow" src="https://github.com/user-attachments/assets/fe97cc07-7f8b-409f-ad33-5e00331a9e58" />
nts)
- [Installation Guide](#installation-guide)
- [Quick Start](#quick-start)
- [Data Availability](#data-availability)
- [License](#license)

## Overview

Spatial transcriptomics (ST) enables profiling of gene expression with spatial information. Accurate identification of spatial domains with similar expression patterns or biological functions is crucial in ST analysis, which requires the capture of spatial continuity of tissue microenvironment. We propose **GRACE**, a novel spatial domain identification framework for serial sections via spatial expression GRAdient graph and Continual lEarning. GRACE integrates a 3D spatial expression gradient graph to capture continuous biological variations within individual slices, while a sequential continual learning paradigm to enforce microenvironmental consistency across adjacent slices. This dual mechanism effectively bridges intra-slice heterogeneity and inter-slice spatial continuity. Extensive benchmarks demonstrate that GRACE achieves superior performance compared to state-of-the-art methods and exhibits strong robustness across diverse ST platforms. Biologically, GRACE identifies invasive stromal niches in breast cancer and reconstructs intercellular communication networks in colorectal cancer, revealing insights missed by previous research. By preciously modeling the spatial continuity of microenvironments, GRACE facilitates new discoveries in elucidating biological mechanisms from 3D tissue contexts.

<!-- 在这里放你的模型架构图，注意修改图片路径 -->
![GRACE Architecture]<img width="1665" height="1163" alt="workflow" src="https://github.com/user-attachments/assets/6c2337ef-c8d8-4a47-86f9-ece1b0781367" />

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
