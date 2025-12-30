"""
双轨嵌入层设计
轨道A: State Track (细胞状态表征)
轨道B: Pair Track (基因关系表征)
"""

import torch
import torch.nn as nn
import math


class StateEmbedder(nn.Module):
    """
    轨道A: 细胞状态表征 (State Track / MSA Representation)
    将标量表达值 x_ij 转换为向量 s_ij ∈ R^d_model
    
    S_ij = LinearProject(x_ij) + GeneID_Embedding(j)
    """
    
    def __init__(self, num_genes: int = 2048, d_model: int = 64):
        super().__init__()
        self.num_genes = num_genes
        self.d_model = d_model
        
        # 数值投影: 将Float数值映射到d_model维空间
        self.val_proj = nn.Linear(1, d_model)
        
        # 基因身份嵌入: 类似于Position Embedding,但基于Gene ID
        self.gene_emb = nn.Embedding(num_genes, d_model)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.val_proj.weight)
        nn.init.zeros_(self.val_proj.bias)
        nn.init.normal_(self.gene_emb.weight, std=0.02)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 表达矩阵 [B, N] (Log1p标准化)
        
        Returns:
            state: 状态表征 [B, N, d_model]
        """
        B, N = x.shape
        device = x.device
        
        # 数值投影 [B, N, 1] -> [B, N, d_model]
        val_vec = self.val_proj(x.unsqueeze(-1))
        
        # 基因索引 [0, 1, ..., N-1]
        ids = torch.arange(N, device=device)
        
        # 基因身份嵌入 [N, d_model]
        id_vec = self.gene_emb(ids)
        
        # 广播相加 [B, N, d_model] + [N, d_model] -> [B, N, d_model]
        return val_vec + id_vec


class PairEmbedder(nn.Module):
    """
    轨道B: 基因关系表征 (Pair Track / GRN Representation)
    初始化 N x N x d_pair 的关系矩阵
    
    支持两种初始化策略:
    1. 冷启动 (Learned Bias): 可学习的参数,从零开始
    2. 热启动 (Prior Knowledge): 基于皮尔逊相关系数的先验
    """
    
    def __init__(
        self, 
        num_genes: int = 2048, 
        d_pair: int = 16,
        use_prior: bool = False,
        num_bins: int = 32
    ):
        super().__init__()
        self.num_genes = num_genes
        self.d_pair = d_pair
        self.use_prior = use_prior
        
        if use_prior:
            # 热启动: 将离散化的相关系数通过Embedding映射
            self.corr_bins = num_bins
            self.corr_embedding = nn.Embedding(num_bins, d_pair)
            # 注册buffer用于存储相关系数矩阵的bin索引
            self.register_buffer('corr_bin_indices', None)
        else:
            # 冷启动: 可学习的偏置参数
            self.pair_bias = nn.Parameter(
                torch.randn(num_genes, num_genes, d_pair) * 0.02
            )
        
        # 投影层用于融合信息
        self.proj = nn.Linear(d_pair, d_pair)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        if self.use_prior:
            nn.init.normal_(self.corr_embedding.weight, std=0.02)
    
    def set_prior_correlation(self, corr_matrix: torch.Tensor):
        """
        设置先验相关系数矩阵 (用于热启动)
        
        Args:
            corr_matrix: 皮尔逊相关系数矩阵 [N, N], 值域 [-1, 1]
        """
        if not self.use_prior:
            raise ValueError("use_prior must be True to set prior correlation")
        
        # 将相关系数离散化为bins
        # [-1, 1] -> [0, num_bins-1]
        normalized = (corr_matrix + 1) / 2  # [0, 1]
        bin_indices = (normalized * (self.corr_bins - 1)).long()
        bin_indices = torch.clamp(bin_indices, 0, self.corr_bins - 1)
        
        self.corr_bin_indices = bin_indices
    
    def forward(self, batch_size: int = None) -> torch.Tensor:
        """
        Args:
            batch_size: 可选,用于batch广播
        
        Returns:
            pair: 关系表征 [N, N, d_pair]
        """
        if self.use_prior and self.corr_bin_indices is not None:
            # 热启动: 从相关系数bins获取嵌入
            pair = self.corr_embedding(self.corr_bin_indices)
        else:
            # 冷启动: 使用可学习的偏置
            pair = self.pair_bias
        
        # 投影
        pair = self.proj(pair)
        
        return pair
