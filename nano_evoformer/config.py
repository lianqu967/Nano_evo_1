"""
Nano-Evoformer 配置文件
定义所有超参数和模型配置
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class NanoEvoformerConfig:
    """Nano-Evoformer模型配置类"""
    
    # 基因数量 (固定为2048个高变基因)
    num_genes: int = 2048
    
    # Batch Size (包括1个anchor + 63个neighbors)
    batch_size: int = 64
    
    # State Track (轨道A) 隐藏维度
    d_model: int = 64
    
    # Pair Track (轨道B) 隐藏维度 (轻量化设计)
    d_pair: int = 16
    
    # Evoformer Block 数量
    num_blocks: int = 3
    
    # 注意力头数
    num_heads: int = 4
    
    # 前馈网络扩展因子
    ffn_expansion: int = 4
    
    # 三角更新瓶颈层维度 (从16降到4)
    triangle_c_mid: int = 4
    
    # Dropout 概率
    dropout: float = 0.1
    
    # 掩码比例 (初始)
    mask_ratio: float = 0.15
    
    # 损失函数权重
    lambda_sparse: float = 0.01      # 稀疏性正则化
    lambda_cons: float = 0.1         # 自洽性损失
    
    # 训练超参数
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    max_grad_norm: float = 1.0
    
    # KNN 采样器参数
    knn_k: int = 63                  # 邻居数量
    pca_dim: int = 50                # PCA降维维度
    
    # 混合精度
    use_bf16: bool = True
    
    # 梯度检查点
    use_checkpointing: bool = True
    
    # 设备
    device: str = "cuda"
    
    def __post_init__(self):
        """验证配置参数"""
        assert self.d_model % self.num_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
        assert self.batch_size == self.knn_k + 1, \
            f"batch_size ({self.batch_size}) should equal knn_k + 1 ({self.knn_k + 1})"
