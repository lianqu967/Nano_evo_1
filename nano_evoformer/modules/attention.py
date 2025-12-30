"""
横纵轴注意力机制
- Row Attention: 横向注意力 (动态同源逻辑)
- Column Attention: 纵向注意力 (带Pair Bias)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RowAttention(nn.Module):
    """
    横向注意力 (Row-wise / MSALike Attention)
    对Batch维度进行注意力操作,实现"动态同源"逻辑
    
    细胞i发现自己在某基因上缺失,但跟它相似的邻居细胞j,k有高表达,
    于是细胞i决定"随大流",修补这个值
    """
    
    def __init__(self, d_model: int = 64, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        
        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        
        # QKV投影
        self.qkv = nn.Linear(d_model, 3 * d_model)
        
        # 输出投影
        self.out_proj = nn.Linear(d_model, d_model)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 状态张量 [B, N, D]
        
        Returns:
            out: 更新后的状态 [B, N, D]
        """
        B, N, D = x.shape
        
        # 转置: [B, N, D] -> [N, B, D]
        # 现在 N 是 batch size, B 是 sequence length
        x = x.permute(1, 0, 2)
        
        # QKV投影: [N, B, 3D]
        qkv = self.qkv(x)
        qkv = qkv.reshape(N, B, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, N, H, B, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]  # 每个 [N, H, B, head_dim]
        
        # 使用 FlashAttention (PyTorch 2.0+ SDPA)
        # 期望输入形状: [batch, heads, seq_len, head_dim]
        # 这里 batch=N, seq_len=B
        dropout_p = self.dropout if self.training else 0.0
        
        out = F.scaled_dot_product_attention(
            q, k, v, 
            dropout_p=dropout_p,
            is_causal=False
        )  # [N, H, B, head_dim]
        
        # 重塑输出
        out = out.permute(0, 2, 1, 3)  # [N, B, H, head_dim]
        out = out.reshape(N, B, D)  # [N, B, D]
        
        # 输出投影
        out = self.out_proj(out)
        
        # 转置回来: [N, B, D] -> [B, N, D]
        out = out.permute(1, 0, 2)
        
        return out


class ColumnAttention(nn.Module):
    """
    纵向偏置注意力 (Column-wise Attention with Pair Bias)
    在计算注意力时注入轨道B的结构信息
    
    如果轨道B显示"A是B的上游调控者",那么即使在当前细胞里B的表达量很微弱,
    模型也会强制A给予B极高的关注度,从而把B的信号放大
    """
    
    def __init__(
        self, 
        d_model: int = 64, 
        d_pair: int = 16,
        num_heads: int = 4, 
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.d_pair = d_pair
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # QKV投影
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        # Pair Bias投影: d_pair -> num_heads
        self.pair_bias_proj = nn.Linear(d_pair, num_heads, bias=False)
        
        # 输出投影
        self.out_proj = nn.Linear(d_model, d_model)
        
        self._init_weights()
    
    def _init_weights(self):
        for proj in [self.q_proj, self.k_proj, self.v_proj, self.out_proj]:
            nn.init.xavier_uniform_(proj.weight)
            nn.init.zeros_(proj.bias)
        nn.init.zeros_(self.pair_bias_proj.weight)
    
    def forward(
        self, 
        x: torch.Tensor, 
        pair: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: 状态张量 [B, N, D]
            pair: 关系张量 [N, N, d_pair]
        
        Returns:
            out: 更新后的状态 [B, N, D]
        """
        B, N, D = x.shape
        
        # QKV投影
        q = self.q_proj(x)  # [B, N, D]
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # 重塑为多头
        q = q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, head_dim]
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力分数
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # [B, H, N, N]
        
        # 注入Pair Bias
        # pair: [N, N, d_pair] -> [N, N, num_heads] -> [1, H, N, N]
        pair_bias = self.pair_bias_proj(pair)  # [N, N, H]
        pair_bias = pair_bias.permute(2, 0, 1).unsqueeze(0)  # [1, H, N, N]
        
        # 添加偏置
        attn = attn + pair_bias
        
        # Softmax
        attn = F.softmax(attn, dim=-1)
        
        # Dropout
        if self.training:
            attn = F.dropout(attn, p=self.dropout)
        
        # 应用注意力
        out = torch.matmul(attn, v)  # [B, H, N, head_dim]
        
        # 重塑输出
        out = out.transpose(1, 2).reshape(B, N, D)  # [B, N, D]
        
        # 输出投影
        out = self.out_proj(out)
        
        return out
