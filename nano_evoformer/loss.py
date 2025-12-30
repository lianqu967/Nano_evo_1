"""
组合损失函数设计
- L_recon: 掩码重建损失
- L_sparse: 稀疏性正则化
- L_cons: 自洽性损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class MaskedReconstructionLoss(nn.Module):
    """
    掩码重建损失 (Masked Reconstruction Loss)
    
    只检查模型填补那些"被挖掉的空"填得对不对
    防止模型学会"抄袭"(Identity Mapping)
    
    L_recon = (1/sum(M)) * sum(M_ij * (Y_ij - Y_hat_ij)^2)
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(
        self, 
        pred: torch.Tensor, 
        target: torch.Tensor, 
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: 预测表达量 [B, N]
            target: 目标表达量 [B, N]
            mask: 掩码矩阵 [B, N], 1=被mask的位置
        
        Returns:
            loss: 标量损失值
        """
        # 逐元素MSE
        loss = F.mse_loss(pred, target, reduction='none')
        
        # 只计算mask位置的损失
        masked_loss = (loss * mask).sum()
        
        # 归一化
        num_masked = mask.sum() + 1e-6
        loss = masked_loss / num_masked
        
        return loss


class SparsityLoss(nn.Module):
    """
    稀疏性正则化 (Sparsity Regularization)
    
    生物学常识: 基因调控网络是稀疏的
    一个基因不可能同时调控其他2000个基因
    
    L_sparse = (1/N^2) * sum|A_ij|
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, adj_matrix: torch.Tensor) -> torch.Tensor:
        """
        Args:
            adj_matrix: GRN邻接矩阵 [N, N]
        
        Returns:
            loss: L1稀疏性损失
        """
        N = adj_matrix.shape[0]
        loss = adj_matrix.abs().sum() / (N * N)
        return loss


class ConsistencyLoss(nn.Module):
    """
    自洽性损失 (Consistency Loss)
    
    确保"两条轨道"不打架:
    轨道A预测的表达量数据算出来的相关性,
    应该和轨道B预测的关系图长得差不多
    
    L_cons = ||Corr(Y_hat) - Symmetrize(A)||_F^2
    """
    
    def __init__(self):
        super().__init__()
    
    def _compute_correlation(self, x: torch.Tensor) -> torch.Tensor:
        """
        计算皮尔逊相关系数矩阵
        
        Args:
            x: [B, N] 表达矩阵
        
        Returns:
            corr: [N, N] 相关系数矩阵
        """
        # 中心化
        x_centered = x - x.mean(dim=0, keepdim=True)
        
        # 标准化
        std = x_centered.std(dim=0, keepdim=True) + 1e-6
        x_normalized = x_centered / std
        
        # 相关系数矩阵
        B = x.shape[0]
        corr = torch.mm(x_normalized.T, x_normalized) / B
        
        return corr
    
    def _symmetrize(self, A: torch.Tensor) -> torch.Tensor:
        """对称化邻接矩阵"""
        return (A + A.T) / 2
    
    def forward(
        self, 
        expr_pred: torch.Tensor, 
        grn_pred: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            expr_pred: 预测表达量 [B, N]
            grn_pred: GRN邻接矩阵 [N, N]
        
        Returns:
            loss: Frobenius范数损失
        """
        # 计算预测表达量的相关系数
        corr = self._compute_correlation(expr_pred)
        
        # 将相关系数归一化到[0,1]范围,与GRN对齐
        corr_normalized = (corr + 1) / 2
        
        # 对称化GRN
        grn_sym = self._symmetrize(grn_pred)
        
        # Frobenius范数
        loss = F.mse_loss(corr_normalized, grn_sym)
        
        return loss


class NanoEvoformerLoss(nn.Module):
    """
    Nano-Evoformer 总损失函数
    
    L_total = L_recon + λ1 * L_sparse + λ2 * L_cons
    
    建议超参数:
    - λ1 = 0.01 (稀疏性)
    - λ2 = 0.1 (自洽性)
    """
    
    def __init__(
        self, 
        lambda_sparse: float = 0.01,
        lambda_cons: float = 0.1,
        use_consistency: bool = True
    ):
        super().__init__()
        self.lambda_sparse = lambda_sparse
        self.lambda_cons = lambda_cons
        self.use_consistency = use_consistency
        
        self.recon_loss = MaskedReconstructionLoss()
        self.sparse_loss = SparsityLoss()
        self.cons_loss = ConsistencyLoss()
    
    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        target: torch.Tensor,
        mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs: 模型输出字典
                - 'expr_pred': [B, N]
                - 'grn_pred': [N, N]
            target: 目标表达量 [B, N]
            mask: 掩码矩阵 [B, N]
        
        Returns:
            losses: 损失字典
                - 'total': 总损失
                - 'recon': 重建损失
                - 'sparse': 稀疏性损失
                - 'cons': 自洽性损失
        """
        expr_pred = outputs['expr_pred']
        grn_pred = outputs['grn_pred']
        
        # 重建损失
        l_recon = self.recon_loss(expr_pred, target, mask)
        
        # 稀疏性损失
        l_sparse = self.sparse_loss(grn_pred)
        
        # 自洽性损失
        if self.use_consistency:
            l_cons = self.cons_loss(expr_pred, grn_pred)
        else:
            l_cons = torch.tensor(0.0, device=expr_pred.device)
        
        # 总损失
        total_loss = l_recon + self.lambda_sparse * l_sparse + self.lambda_cons * l_cons
        
        return {
            'total': total_loss,
            'recon': l_recon,
            'sparse': l_sparse,
            'cons': l_cons
        }
