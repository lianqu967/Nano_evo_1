"""
输出解码头
- ExpressionHead: 表达量重建头 (轨道A输出)
- GRNHead: 调控网络推断头 (轨道B输出)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ExpressionHead(nn.Module):
    """
    表达量重建头 (Imputation Head)
    
    任务: 类似完形填空,预测被Mask掉的基因的真实表达量
    关键: 输出必须是非负的(基因表达量不可能为负数)
    
    Architecture:
        LayerNorm -> Linear(D->D/2) -> GeLU -> Linear(D/2->1) -> Softplus
    """
    
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.d_model = d_model
        
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Softplus()  # f(x) = log(1 + exp(x)), smooth ReLU, ensures non-negativity
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: 状态张量 [B, N, d_model]
        
        Returns:
            expr: 预测的表达量 [B, N]
        """
        # [B, N, d_model] -> [B, N, 1] -> [B, N]
        expr = self.head(state).squeeze(-1)
        return expr


class GRNHead(nn.Module):
    """
    调控网络推断头 (GRN Head)
    
    任务: 绘制基因调控网络图
    有向性: 基因调控是有向的 (A调控B ≠ B调控A)
    
    Architecture:
        LayerNorm -> Linear(D_pair->1) -> Sigmoid
    
    Output: N x N 的邻接矩阵,数值代表调控强度/概率
    """
    
    def __init__(self, d_pair: int = 16):
        super().__init__()
        self.d_pair = d_pair
        
        self.layer_norm = nn.LayerNorm(d_pair)
        self.proj = nn.Linear(d_pair, 1)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
    
    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pair: 关系张量 [N, N, d_pair]
        
        Returns:
            adj: 邻接矩阵 [N, N], 值域[0, 1]
                 A_ij 代表 Gene_i -> Gene_j 的调控强度
        """
        # LayerNorm
        pair = self.layer_norm(pair)
        
        # 投影 [N, N, d_pair] -> [N, N, 1]
        adj = self.proj(pair)
        
        # Sigmoid确保输出在[0, 1]范围
        adj = torch.sigmoid(adj)
        
        # 去除最后一个维度 [N, N, 1] -> [N, N]
        adj = adj.squeeze(-1)
        
        return adj
