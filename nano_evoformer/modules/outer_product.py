"""
外积平均机制 (Outer Product Mean)
连接"观察（轨道A）"和"理论（轨道B）"的桥梁

将瞬时的共表达观测转化为持久的调控关系记忆
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OuterProductMean(nn.Module):
    """
    外积平均模块
    
    机制:
    - 遍历当前Batch里的所有细胞
    - 如果在大多数细胞里Gene A变大时Gene B也变大(共变),
      生成一个"A-B强相关"的信号并累加到轨道B中
    
    这本质上是在计算广义协方差矩阵,但配合神经网络的非线性投影,
    能够捕捉到非线性的共表达关系(如XOR或阈值响应)
    """
    
    def __init__(
        self, 
        d_model: int = 64, 
        d_pair: int = 16, 
        c_hidden: int = 16,
        dropout: float = 0.1
    ):
        """
        Args:
            d_model: State Track维度
            d_pair: Pair Track维度
            c_hidden: 中间投影维度
            dropout: Dropout概率
        """
        super().__init__()
        self.d_model = d_model
        self.d_pair = d_pair
        self.c_hidden = c_hidden
        self.dropout = dropout
        
        # Layer Normalization
        self.layer_norm = nn.LayerNorm(d_model)
        
        # 左右投影
        self.left_proj = nn.Linear(d_model, c_hidden)
        self.right_proj = nn.Linear(d_model, c_hidden)
        
        # 输出投影
        self.out_proj = nn.Linear(c_hidden * c_hidden, d_pair)
        
        self._init_weights()
    
    def _init_weights(self):
        for proj in [self.left_proj, self.right_proj, self.out_proj]:
            nn.init.xavier_uniform_(proj.weight)
            nn.init.zeros_(proj.bias)
    
    def forward(
        self, 
        state: torch.Tensor, 
        pair: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            state: 状态张量 [B, N, d_model]
            pair: 关系张量 [N, N, d_pair]
        
        Returns:
            pair_updated: 更新后的关系张量 [N, N, d_pair]
        """
        B, N, _ = state.shape
        
        # 1. LayerNorm
        state = self.layer_norm(state)
        
        # 2. 左右投影
        # [B, N, d_model] -> [B, N, c_hidden]
        left = self.left_proj(state)
        right = self.right_proj(state)
        
        # 3. 外积平均 (优化实现,避免显式构建4D张量)
        # 直接在Batch维度求平均
        # left: [B, N, c_hidden], right: [B, N, c_hidden]
        # 目标: [N, N, c_hidden * c_hidden]
        
        # 使用einsum计算外积并平均
        # 'bic, bjd -> ijcd' 然后取mean over b
        # 重塑为更高效的计算方式
        
        # [B, N, c] -> [N, c, B]
        left_t = left.permute(1, 2, 0)  # [N, c_hidden, B]
        right_t = right.permute(1, 0, 2)  # [N, B, c_hidden]
        
        # 对每个位置计算外积
        # 使用批量矩阵乘法
        # outer[i, j] = mean_b(left[b, i] outer right[b, j])
        
        # 更高效的实现: 使用einsum
        # [B, N, c] x [B, N, c] -> [N, N, c, c]
        outer = torch.einsum('bic,bjd->ijcd', left, right)
        outer = outer / B  # 平均
        
        # 4. 展平并投影
        # [N, N, c_hidden, c_hidden] -> [N, N, c_hidden * c_hidden]
        outer = outer.reshape(N, N, -1)
        
        # 投影到d_pair维度
        update = self.out_proj(outer)  # [N, N, d_pair]
        
        # 5. Dropout和残差
        update = F.dropout(update, p=self.dropout, training=self.training)
        pair_updated = pair + update
        
        return pair_updated
