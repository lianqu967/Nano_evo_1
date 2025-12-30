"""
Nano-Evoformer Block
核心进化块,包含双轨协同迭代机制
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .attention import RowAttention, ColumnAttention
from .triangular import TriangularUpdateBlock
from .outer_product import OuterProductMean
from .ffn import FeedForward, PairFeedForward


class NanoEvoformerBlock(nn.Module):
    """
    Nano-Evoformer 进化块
    
    双轨协同迭代:
    1. 细胞状态根据基因关系调整 (Col-Attention with Pair Bias)
    2. 基因关系根据细胞状态更新 (Outer Product Mean)
    3. 逻辑一致性约束 (Triangular Update)
    
    每层采用 Pre-LayerNorm 和残差连接:
    x_l+1 = x_l + Module(LayerNorm(x_l))
    """
    
    def __init__(
        self,
        d_model: int = 64,
        d_pair: int = 16,
        num_heads: int = 4,
        ffn_expansion: int = 4,
        triangle_c_mid: int = 4,
        dropout: float = 0.1,
        use_checkpointing: bool = True
    ):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        
        # ========== State Track 更新模块 ==========
        
        # 1. Row-wise Attention (横向注意力)
        self.row_attn_norm = nn.LayerNorm(d_model)
        self.row_attn = RowAttention(d_model, num_heads, dropout)
        
        # 2. Column-wise Attention with Pair Bias (纵向注意力)
        self.col_attn_norm = nn.LayerNorm(d_model)
        self.col_attn = ColumnAttention(d_model, d_pair, num_heads, dropout)
        
        # 3. State FFN (前馈网络)
        self.state_ffn_norm = nn.LayerNorm(d_model)
        self.state_ffn = FeedForward(d_model, ffn_expansion, dropout)
        
        # ========== Pair Track 更新模块 ==========
        
        # 4. Outer Product Mean (外积平均)
        self.outer_product = OuterProductMean(d_model, d_pair, d_pair, dropout)
        
        # 5. Triangular Update (三角更新)
        self.triangular_update = TriangularUpdateBlock(d_pair, triangle_c_mid, dropout)
        
        # 6. Pair FFN (前馈网络)
        self.pair_ffn = PairFeedForward(d_pair, 2, dropout)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def _state_forward(
        self, 
        state: torch.Tensor, 
        pair: torch.Tensor
    ) -> torch.Tensor:
        """State Track前向传播"""
        # Row-wise Attention
        state = state + self.dropout(
            self.row_attn(self.row_attn_norm(state))
        )
        
        # Column-wise Attention with Pair Bias
        state = state + self.dropout(
            self.col_attn(self.col_attn_norm(state), pair)
        )
        
        # FFN
        state = state + self.dropout(
            self.state_ffn(self.state_ffn_norm(state))
        )
        
        return state
    
    def _pair_forward(
        self, 
        state: torch.Tensor, 
        pair: torch.Tensor
    ) -> torch.Tensor:
        """Pair Track前向传播"""
        # Outer Product Mean
        pair = self.outer_product(state, pair)
        
        # Triangular Update (核心的逻辑一致性约束)
        pair = self.triangular_update(pair)
        
        # FFN
        pair = self.pair_ffn(pair)
        
        return pair
    
    def forward(
        self, 
        state: torch.Tensor, 
        pair: torch.Tensor
    ) -> tuple:
        """
        Args:
            state: 状态张量 [B, N, d_model]
            pair: 关系张量 [N, N, d_pair]
        
        Returns:
            state: 更新后的状态 [B, N, d_model]
            pair: 更新后的关系 [N, N, d_pair]
        """
        if self.use_checkpointing and self.training:
            # 使用梯度检查点节省显存
            state = checkpoint(
                self._state_forward, 
                state, 
                pair,
                use_reentrant=False
            )
            pair = checkpoint(
                self._pair_forward,
                state,
                pair,
                use_reentrant=False
            )
        else:
            state = self._state_forward(state, pair)
            pair = self._pair_forward(state, pair)
        
        return state, pair
