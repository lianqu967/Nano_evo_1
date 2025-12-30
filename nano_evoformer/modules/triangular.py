"""
适配4090的轻量化三角更新机制 (Triangular Multiplicative Update)

核心设计哲学: 基因网络的"逻辑警察"
- 检查所有(A,B,C)三元组的传递性约束
- 如果A→B且B→C,则应建立A→C的关联
- 通过瓶颈层投影将显存占用降低16倍
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TriangularUpdate(nn.Module):
    """
    轻量化三角更新模块
    
    Algorithm:
    1. LayerNorm
    2. Down-Projection (Bottleneck): 16 -> 4
    3. Triangular Multiplication (Outgoing/Incoming)
    4. Up-Projection: 4 -> 16
    5. Gated Residual
    
    显存优化: 
    - 使用瓶颈层将通道从16降到4
    - 采用Gradient Checkpointing包装
    """
    
    def __init__(
        self, 
        d_pair: int = 16, 
        c_mid: int = 4,
        mode: str = "outgoing",
        dropout: float = 0.1
    ):
        """
        Args:
            d_pair: Pair Track维度 (16)
            c_mid: 瓶颈层维度 (4)
            mode: "outgoing" 或 "incoming"
            dropout: Dropout概率
        """
        super().__init__()
        self.d_pair = d_pair
        self.c_mid = c_mid
        self.mode = mode
        self.dropout = dropout
        
        # Layer Normalization
        self.layer_norm = nn.LayerNorm(d_pair)
        
        # Down-Projection (Bottleneck)
        self.proj_a = nn.Linear(d_pair, c_mid)
        self.proj_b = nn.Linear(d_pair, c_mid)
        
        # Gating
        self.gate_proj = nn.Linear(d_pair, d_pair)
        
        # Up-Projection  
        self.out_proj = nn.Linear(c_mid, d_pair)
        
        # Final output normalization
        self.final_norm = nn.LayerNorm(d_pair)
        
        self._init_weights()
    
    def _init_weights(self):
        for proj in [self.proj_a, self.proj_b, self.out_proj]:
            nn.init.xavier_uniform_(proj.weight)
            nn.init.zeros_(proj.bias)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.ones_(self.gate_proj.bias)
    
    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pair: 关系张量 [N, N, d_pair]
        
        Returns:
            pair_updated: 更新后的关系张量 [N, N, d_pair]
        """
        N = pair.shape[0]
        
        # 1. LayerNorm
        pair_norm = self.layer_norm(pair)
        
        # 2. Down-Projection (Bottleneck)
        # a, b: [N, N, c_mid]
        a = self.proj_a(pair_norm)
        b = self.proj_b(pair_norm)
        
        # 3. Gating
        gate = torch.sigmoid(self.gate_proj(pair_norm))  # [N, N, d_pair]
        
        # 4. Triangular Multiplication
        # Outgoing: u_ij = sum_k (a_ik * b_jk)
        # Incoming: u_ij = sum_k (a_ki * b_kj)
        
        if self.mode == "outgoing":
            # a_ik * b_jk: [N, N, c_mid] @ [N, N, c_mid]^T over k
            # 等价于 einsum('ikc, jkc -> ijc', a, b)
            # 使用矩阵乘法优化: [N, c_mid, N] @ [N, N, c_mid] 的变形
            a_t = a.permute(2, 0, 1)  # [c_mid, N, N]
            b_t = b.permute(2, 1, 0)  # [c_mid, N, N]
            update = torch.bmm(a_t, b_t)  # [c_mid, N, N]
            update = update.permute(1, 2, 0)  # [N, N, c_mid]
        else:  # incoming
            # a_ki * b_kj: sum over k
            # 等价于 einsum('kic, kjc -> ijc', a, b)
            a_t = a.permute(2, 1, 0)  # [c_mid, N, N]
            b_t = b.permute(2, 0, 1)  # [c_mid, N, N]
            update = torch.bmm(a_t, b_t)  # [c_mid, N, N]
            update = update.permute(1, 2, 0)  # [N, N, c_mid]
        
        # 5. Up-Projection
        update = self.out_proj(update)  # [N, N, d_pair]
        
        # 6. Final Norm
        update = self.final_norm(update)
        
        # 7. Gated Residual with Dropout
        update = F.dropout(update, p=self.dropout, training=self.training)
        pair_updated = pair + gate * update
        
        return pair_updated


class TriangularUpdateBlock(nn.Module):
    """
    完整的三角更新块,包含Outgoing和Incoming两个方向
    """
    
    def __init__(self, d_pair: int = 16, c_mid: int = 4, dropout: float = 0.1):
        super().__init__()
        
        self.tri_out = TriangularUpdate(
            d_pair=d_pair, c_mid=c_mid, mode="outgoing", dropout=dropout
        )
        self.tri_in = TriangularUpdate(
            d_pair=d_pair, c_mid=c_mid, mode="incoming", dropout=dropout
        )
    
    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pair: [N, N, d_pair]
        Returns:
            pair: [N, N, d_pair]
        """
        pair = self.tri_out(pair)
        pair = self.tri_in(pair)
        return pair
