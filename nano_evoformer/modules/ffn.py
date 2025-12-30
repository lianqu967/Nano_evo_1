"""
前馈网络 (Feed-Forward Network / Transition)
标准的两层MLP,带有GeLU激活和可选的GLU门控
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    """
    前馈网络模块
    
    Structure: Linear -> GeLU -> Linear
    Expansion Factor: 4 (64 -> 256 -> 64)
    """
    
    def __init__(
        self, 
        d_model: int = 64, 
        expansion_factor: int = 4, 
        dropout: float = 0.1,
        use_glu: bool = False
    ):
        """
        Args:
            d_model: 输入/输出维度
            expansion_factor: 扩展因子
            dropout: Dropout概率
            use_glu: 是否使用Gated Linear Unit
        """
        super().__init__()
        self.d_model = d_model
        self.hidden_dim = d_model * expansion_factor
        self.use_glu = use_glu
        self.dropout = dropout
        
        if use_glu:
            # GLU: (x W1 + b1) * sigmoid(x W2 + b2)
            self.fc1 = nn.Linear(d_model, self.hidden_dim * 2)
        else:
            self.fc1 = nn.Linear(d_model, self.hidden_dim)
        
        self.fc2 = nn.Linear(self.hidden_dim, d_model)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: 输入张量 [..., d_model]
        
        Returns:
            out: 输出张量 [..., d_model]
        """
        if self.use_glu:
            # GLU激活
            h = self.fc1(x)
            h, gate = h.chunk(2, dim=-1)
            h = h * torch.sigmoid(gate)
        else:
            # 标准GeLU激活
            h = self.fc1(x)
            h = F.gelu(h)
        
        h = F.dropout(h, p=self.dropout, training=self.training)
        out = self.fc2(h)
        
        return out


class PairFeedForward(nn.Module):
    """
    Pair Track专用的前馈网络
    维度更小以节省显存
    """
    
    def __init__(
        self, 
        d_pair: int = 16, 
        expansion_factor: int = 2,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_pair = d_pair
        self.hidden_dim = d_pair * expansion_factor
        self.dropout = dropout
        
        self.layer_norm = nn.LayerNorm(d_pair)
        self.fc1 = nn.Linear(d_pair, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, d_pair)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
    
    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pair: [N, N, d_pair]
        Returns:
            pair: [N, N, d_pair]
        """
        residual = pair
        pair = self.layer_norm(pair)
        pair = self.fc1(pair)
        pair = F.gelu(pair)
        pair = F.dropout(pair, p=self.dropout, training=self.training)
        pair = self.fc2(pair)
        return residual + pair
