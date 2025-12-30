"""
Nano-Evoformer: 单细胞演化结构网络
基于AlphaFold 2的结构化演化思想，适配RTX 4090的轻量化设计
"""

from .model import NanoEvoformer
from .config import NanoEvoformerConfig
from .trainer import Trainer
from .data import HomologousSampler, SingleCellDataset

__version__ = "0.1.0"
__all__ = [
    "NanoEvoformer",
    "NanoEvoformerConfig", 
    "Trainer",
    "HomologousSampler",
    "SingleCellDataset",
]
