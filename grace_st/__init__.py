# grace_st/__init__.py
from .train import train, extract_embedding
from .continual import run_continual_pipeline
from .preprocess import set_random_seed, adata_preprocess_hvg, adata_preprocess_align
from .clustering import clustering, calculate_clustering_metrics
from .model import GRACE

__version__ = "0.1.0"
__author__ = "Meiyi Zhang"