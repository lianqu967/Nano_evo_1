"""
工具函数
- 显存监控
- 评估指标
- 可视化
- GRN分析
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple
import json
from pathlib import Path


def get_gpu_memory_usage() -> Dict[str, float]:
    """
    获取GPU显存使用情况
    
    Returns:
        dict: 显存统计 (GB)
    """
    if not torch.cuda.is_available():
        return {'available': False}
    
    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    max_allocated = torch.cuda.max_memory_allocated() / 1e9
    
    return {
        'allocated_gb': allocated,
        'reserved_gb': reserved,
        'max_allocated_gb': max_allocated
    }


def print_gpu_memory():
    """打印GPU显存使用情况"""
    stats = get_gpu_memory_usage()
    if stats.get('available', True):
        print(f"GPU Memory: {stats['allocated_gb']:.2f}GB allocated, "
              f"{stats['reserved_gb']:.2f}GB reserved, "
              f"{stats['max_allocated_gb']:.2f}GB max")
    else:
        print("GPU not available")


def compute_pearson_correlation(
    pred: torch.Tensor, 
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> float:
    """
    计算皮尔逊相关系数
    
    Args:
        pred: 预测值 [B, N]
        target: 目标值 [B, N]
        mask: 可选掩码 [B, N]
    
    Returns:
        pcc: 皮尔逊相关系数
    """
    if mask is not None:
        pred = pred[mask.bool()]
        target = target[mask.bool()]
    else:
        pred = pred.flatten()
        target = target.flatten()
    
    # 中心化
    pred_centered = pred - pred.mean()
    target_centered = target - target.mean()
    
    # 相关系数
    numerator = (pred_centered * target_centered).sum()
    denominator = torch.sqrt((pred_centered ** 2).sum() * (target_centered ** 2).sum())
    
    pcc = numerator / (denominator + 1e-8)
    
    return pcc.item()


def compute_mse(
    pred: torch.Tensor, 
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> float:
    """
    计算均方误差
    
    Args:
        pred: 预测值 [B, N]
        target: 目标值 [B, N]
        mask: 可选掩码 [B, N]
    
    Returns:
        mse: 均方误差
    """
    if mask is not None:
        diff = (pred - target) ** 2
        mse = (diff * mask).sum() / (mask.sum() + 1e-8)
    else:
        mse = ((pred - target) ** 2).mean()
    
    return mse.item()


def evaluate_imputation(
    model,
    dataloader,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    评估去噪/填充性能
    
    Args:
        model: Nano-Evoformer模型
        dataloader: 数据加载器
        device: 设备
    
    Returns:
        metrics: 评估指标
    """
    model.eval()
    
    all_pcc = []
    all_mse = []
    
    with torch.no_grad():
        for batch in dataloader:
            input_data = batch['input'].squeeze(0).to(device)
            target = batch['target'].squeeze(0).to(device)
            mask = batch['mask'].squeeze(0).to(device)
            
            outputs = model(input_data)
            pred = outputs['expr_pred']
            
            # 只在mask位置评估
            pcc = compute_pearson_correlation(pred, target, mask)
            mse = compute_mse(pred, target, mask)
            
            all_pcc.append(pcc)
            all_mse.append(mse)
    
    return {
        'pcc': np.mean(all_pcc),
        'pcc_std': np.std(all_pcc),
        'mse': np.mean(all_mse),
        'mse_std': np.std(all_mse)
    }


def evaluate_grn(
    pred_adj: torch.Tensor,
    gt_adj: torch.Tensor
) -> Dict[str, float]:
    """
    评估GRN预测性能
    
    Args:
        pred_adj: 预测邻接矩阵 [N, N]
        gt_adj: 真实邻接矩阵 [N, N]
    
    Returns:
        metrics: 评估指标 (AUROC, AUPRC)
    """
    from sklearn.metrics import roc_auc_score, average_precision_score
    
    # 展平
    y_true = gt_adj.cpu().numpy().flatten()
    y_scores = pred_adj.cpu().numpy().flatten()
    
    # 计算指标
    auroc = roc_auc_score(y_true, y_scores)
    auprc = average_precision_score(y_true, y_scores)
    
    return {
        'auroc': auroc,
        'auprc': auprc
    }


def find_hub_genes(
    adj_matrix: torch.Tensor,
    gene_names: List[str],
    top_k: int = 10,
    threshold: float = 0.1
) -> List[Tuple[str, float]]:
    """
    识别Hub基因 (高出度节点)
    
    Args:
        adj_matrix: 邻接矩阵 [N, N]
        gene_names: 基因名称列表
        top_k: 返回前k个
        threshold: 边阈值
    
    Returns:
        hub_genes: [(gene_name, out_degree), ...]
    """
    # 二值化
    adj_binary = (adj_matrix > threshold).float()
    
    # 计算出度
    out_degrees = adj_binary.sum(dim=1)
    
    # 排序
    sorted_indices = torch.argsort(out_degrees, descending=True)
    
    hub_genes = []
    for i in range(min(top_k, len(sorted_indices))):
        idx = sorted_indices[i].item()
        gene = gene_names[idx] if gene_names else f"Gene_{idx}"
        degree = out_degrees[idx].item()
        hub_genes.append((gene, degree))
    
    return hub_genes


def export_grn_to_networkx(
    adj_matrix: torch.Tensor,
    gene_names: Optional[List[str]] = None,
    threshold: float = 0.1
):
    """
    导出GRN到NetworkX图
    
    Args:
        adj_matrix: 邻接矩阵 [N, N]
        gene_names: 基因名称
        threshold: 边阈值
    
    Returns:
        G: NetworkX有向图
    """
    try:
        import networkx as nx
    except ImportError:
        raise ImportError("networkx is required for GRN export")
    
    N = adj_matrix.shape[0]
    
    # 创建有向图
    G = nx.DiGraph()
    
    # 添加节点
    for i in range(N):
        name = gene_names[i] if gene_names else f"Gene_{i}"
        G.add_node(name)
    
    # 添加边
    adj_np = adj_matrix.cpu().numpy()
    for i in range(N):
        for j in range(N):
            if adj_np[i, j] > threshold:
                src = gene_names[i] if gene_names else f"Gene_{i}"
                dst = gene_names[j] if gene_names else f"Gene_{j}"
                G.add_edge(src, dst, weight=adj_np[i, j])
    
    return G


def save_gene_vocab(gene_names: List[str], path: str):
    """保存基因词表"""
    with open(path, 'w') as f:
        json.dump({'genes': gene_names}, f, indent=2)
    print(f"Gene vocabulary saved to {path}")


def load_gene_vocab(path: str) -> List[str]:
    """加载基因词表"""
    with open(path, 'r') as f:
        data = json.load(f)
    return data['genes']


class EarlyStopping:
    """早停策略"""
    
    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.should_stop = False
    
    def __call__(self, loss: float) -> bool:
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """统计模型参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total,
        'trainable': trainable,
        'frozen': total - trainable
    }


def estimate_memory_usage(
    batch_size: int = 64,
    num_genes: int = 2048,
    d_model: int = 64,
    d_pair: int = 16,
    num_blocks: int = 3,
    dtype_bytes: int = 2  # BF16
) -> Dict[str, float]:
    """
    估算显存使用量
    
    Returns:
        memory_gb: 各部分显存占用 (GB)
    """
    B, N, D, P = batch_size, num_genes, d_model, d_pair
    
    # State Track: [B, N, D]
    state_mem = B * N * D * dtype_bytes
    
    # Pair Track: [N, N, P]
    pair_mem = N * N * P * dtype_bytes
    
    # Attention中间结果: [B, H, N, N] (假设4头)
    attn_mem = B * 4 * N * N * dtype_bytes
    
    # 三角更新中间结果: [N, N, c_mid]
    tri_mem = N * N * 4 * dtype_bytes * 2  # outgoing + incoming
    
    # 梯度 (约等于激活值)
    grad_factor = 2 if True else 1  # 训练模式
    
    # 总估算
    total_mem = (state_mem + pair_mem + attn_mem + tri_mem) * num_blocks * grad_factor
    
    return {
        'state_track_gb': state_mem * num_blocks / 1e9,
        'pair_track_gb': pair_mem / 1e9,
        'attention_gb': attn_mem * num_blocks / 1e9,
        'triangular_gb': tri_mem * num_blocks / 1e9,
        'estimated_total_gb': total_mem / 1e9
    }
