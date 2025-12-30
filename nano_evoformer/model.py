"""
Nano-Evoformer 完整模型
基于AlphaFold 2的结构化演化思想,适配RTX 4090
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict

from .config import NanoEvoformerConfig
from .modules.embeddings import StateEmbedder, PairEmbedder
from .modules.block import NanoEvoformerBlock
from .modules.heads import ExpressionHead, GRNHead


class NanoEvoformer(nn.Module):
    """
    Nano-Evoformer: 单细胞演化结构网络
    
    核心架构:
    1. 双轨输入: State Track (B x N x D_model) + Pair Track (N x N x D_pair)
    2. Evoformer Blocks x 3: 包含注意力机制和三角更新
    3. 双任务输出: 表达量预测 + GRN推断
    
    约束:
    - 显存占用 < 16GB (BF16精度)
    - 支持FlashAttention-2加速
    - 端到端可微分
    """
    
    def __init__(self, config: Optional[NanoEvoformerConfig] = None):
        super().__init__()
        
        if config is None:
            config = NanoEvoformerConfig()
        
        self.config = config
        
        # ========== 嵌入层 ==========
        self.state_embedder = StateEmbedder(
            num_genes=config.num_genes,
            d_model=config.d_model
        )
        
        self.pair_embedder = PairEmbedder(
            num_genes=config.num_genes,
            d_pair=config.d_pair,
            use_prior=False  # 默认使用冷启动
        )
        
        # ========== Evoformer Blocks ==========
        self.blocks = nn.ModuleList([
            NanoEvoformerBlock(
                d_model=config.d_model,
                d_pair=config.d_pair,
                num_heads=config.num_heads,
                ffn_expansion=config.ffn_expansion,
                triangle_c_mid=config.triangle_c_mid,
                dropout=config.dropout,
                use_checkpointing=config.use_checkpointing
            )
            for _ in range(config.num_blocks)
        ])
        
        # ========== 输出头 ==========
        self.expr_head = ExpressionHead(config.d_model)
        self.grn_head = GRNHead(config.d_pair)
        
        # 参数统计
        self._count_parameters()
    
    def _count_parameters(self):
        """统计模型参数量"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        self.total_params = total_params
        self.trainable_params = trainable_params
        
        print(f"Nano-Evoformer initialized:")
        print(f"  - Total parameters: {total_params / 1e6:.2f}M")
        print(f"  - Trainable parameters: {trainable_params / 1e6:.2f}M")
    
    def forward(
        self, 
        x: torch.Tensor,
        return_intermediates: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x: 输入表达矩阵 [B, N] (Log1p标准化)
            return_intermediates: 是否返回中间结果
        
        Returns:
            dict containing:
                - 'expr_pred': 预测表达量 [B, N]
                - 'grn_pred': GRN邻接矩阵 [N, N]
                - 'state': (可选) 最终状态表征 [B, N, d_model]
                - 'pair': (可选) 最终关系表征 [N, N, d_pair]
        """
        B, N = x.shape
        
        # ========== 嵌入层 ==========
        # State Track: [B, N] -> [B, N, d_model]
        state = self.state_embedder(x)
        
        # Pair Track: [N, N, d_pair]
        pair = self.pair_embedder(batch_size=B)
        
        # ========== Evoformer Blocks ==========
        for block in self.blocks:
            state, pair = block(state, pair)
        
        # ========== 输出头 ==========
        # 表达量预测: [B, N, d_model] -> [B, N]
        expr_pred = self.expr_head(state)
        
        # GRN预测: [N, N, d_pair] -> [N, N]
        grn_pred = self.grn_head(pair)
        
        outputs = {
            'expr_pred': expr_pred,
            'grn_pred': grn_pred
        }
        
        if return_intermediates:
            outputs['state'] = state
            outputs['pair'] = pair
        
        return outputs
    
    def predict_perturbation(
        self, 
        x: torch.Tensor, 
        target_gene_idx: int, 
        perturb_value: float = 0.0
    ) -> torch.Tensor:
        """
        虚拟基因敲除/过表达 (In Silico Perturbation)
        
        Args:
            x: 输入表达矩阵 [B, N]
            target_gene_idx: 要扰动的基因索引
            perturb_value: 扰动值 (0.0=敲除, 高值=过表达)
        
        Returns:
            delta: 表达变化量 [B, N]
        """
        self.eval()
        
        with torch.no_grad():
            # 1. 基线预测
            base_output = self.forward(x)
            base_expr = base_output['expr_pred']
            
            # 2. 扰动输入
            perturbed_x = x.clone()
            perturbed_x[:, target_gene_idx] = perturb_value
            
            # 3. 扰动后预测
            pert_output = self.forward(perturbed_x)
            pert_expr = pert_output['expr_pred']
            
            # 4. 计算差值
            delta = pert_expr - base_expr
        
        return delta
    
    def get_grn_adjacency(self, x: torch.Tensor, threshold: float = 0.1) -> torch.Tensor:
        """
        获取GRN邻接矩阵
        
        Args:
            x: 输入表达矩阵 [B, N]
            threshold: 阈值,过滤弱连接
        
        Returns:
            adj: 二值邻接矩阵 [N, N]
        """
        self.eval()
        
        with torch.no_grad():
            outputs = self.forward(x)
            grn_pred = outputs['grn_pred']
            
            # 阈值过滤
            adj = (grn_pred > threshold).float()
        
        return adj
    
    @classmethod
    def from_pretrained(cls, path: str, config: Optional[NanoEvoformerConfig] = None):
        """加载预训练模型"""
        if config is None:
            config = NanoEvoformerConfig()
        
        model = cls(config)
        state_dict = torch.load(path, map_location='cpu')
        model.load_state_dict(state_dict)
        
        return model
    
    def save_pretrained(self, path: str):
        """保存模型权重"""
        torch.save(self.state_dict(), path)
