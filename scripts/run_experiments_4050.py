"""
Nano-Evoformer 完整实验评估脚本 (RTX 4050 版本)
==============================================

针对RTX 4050显卡优化的轻量版评估脚本
显存约6GB，需要更小的batch size和更激进的优化

主要调整:
- batch_size: 64 -> 32
- num_genes: 2048 -> 1024 (可选)
- d_model: 64 -> 32
- num_blocks: 3 -> 2
- 更激进的梯度检查点

评估内容:
1. 去噪与重建能力评估 (Part 14.1)
2. 调控网络一致性验证 (Part 14.2)
3. 下游任务基准测试 (Part 14.3)

硬件要求: RTX 4050 (6GB VRAM) 或类似显卡
运行方式:
    python scripts/run_experiments_4050.py --data-path data/your_data.h5ad
"""

import os
import sys
import json
import warnings
import gc
from pathlib import Path
from datetime import datetime

# 添加项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import (
    roc_auc_score, average_precision_score, 
    roc_curve, precision_recall_curve,
    silhouette_score, adjusted_rand_score, normalized_mutual_info_score
)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# 可视化
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['figure.figsize'] = (10, 8)

warnings.filterwarnings('ignore')


# ============================================================================
# RTX 4050 配置 (轻量化版本)
# ============================================================================

CONFIG_4050 = {
    # 模型参数 (轻量化)
    'num_genes': 1024,           # 2048 -> 1024 (减少50%显存)
    'batch_size': 32,            # 64 -> 32
    'd_model': 32,               # 64 -> 32 (减少显存)
    'd_pair': 8,                 # 16 -> 8
    'num_blocks': 2,             # 3 -> 2
    'num_heads': 4,
    'ffn_expansion': 4,
    'triangle_c_mid': 2,         # 4 -> 2 (最小化)
    'dropout': 0.1,
    
    # 训练参数
    'learning_rate': 1e-4,
    'weight_decay': 0.01,
    'warmup_steps': 500,
    'max_grad_norm': 1.0,
    'num_epochs': 30,            # 减少训练轮数
    
    # 损失权重
    'lambda_sparse': 0.01,
    'lambda_cons': 0.1,
    
    # 采样参数
    'knn_k': 31,                 # 63 -> 31
    'pca_dim': 30,               # 50 -> 30
    
    # 优化 (更激进)
    'use_bf16': True,
    'use_checkpointing': True,
    
    # 评估参数
    'mask_ratio_eval': 0.2,
    'grn_threshold': 0.1,
    'num_eval_samples': 300,     # 减少评估样本
    
    # 内存优化
    'clear_cache_interval': 10,  # 定期清理GPU缓存
}


def clear_gpu_memory():
    """清理GPU内存"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


# ============================================================================
# 数据加载与预处理 (4050优化版)
# ============================================================================

def load_h5ad_data(data_path: str, n_top_genes: int = 1024, max_cells: int = 10000):
    """
    加载并预处理h5ad数据 (4050优化版)
    - 限制基因数量为1024
    - 可选限制细胞数量以加速
    """
    import scanpy as sc
    
    print(f"\n{'='*60}")
    print("数据加载与预处理 (4050轻量版)")
    print(f"{'='*60}")
    
    print(f"\n加载数据: {data_path}")
    adata = sc.read_h5ad(data_path)
    print(f"原始数据: {adata.shape[0]} 细胞, {adata.shape[1]} 基因")
    
    # 如果细胞太多，随机采样
    if adata.shape[0] > max_cells:
        print(f"采样 {max_cells} 个细胞以节省内存...")
        indices = np.random.choice(adata.shape[0], max_cells, replace=False)
        adata = adata[indices].copy()
    
    # 质量控制
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    
    # 标准化
    if adata.X.max() > 50:
        print("执行标准化...")
        adata.layers['counts'] = adata.X.copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    
    # 高变基因筛选 (1024个)
    try:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor='seurat_v3', layer='counts')
    except:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes)
    
    adata_hvg = adata[:, adata.var['highly_variable']].copy()
    
    # 提取数据
    data = adata_hvg.X
    if hasattr(data, 'toarray'):
        data = data.toarray()
    data = data.astype(np.float32)
    
    gene_names = adata_hvg.var_names.tolist()
    
    # 获取细胞类型标签
    cell_types = None
    for col in ['cell_type', 'celltype', 'CellType', 'louvain', 'leiden']:
        if col in adata_hvg.obs.columns:
            cell_types = adata_hvg.obs[col].values
            break
    
    if cell_types is None:
        print("运行聚类获取细胞标签...")
        sc.pp.pca(adata_hvg, n_comps=30)
        sc.pp.neighbors(adata_hvg)
        sc.tl.louvain(adata_hvg)
        cell_types = adata_hvg.obs['louvain'].values
    
    cluster_labels = pd.Categorical(cell_types).codes
    
    print(f"\n处理后数据:")
    print(f"  形状: {data.shape}")
    print(f"  值范围: [{data.min():.3f}, {data.max():.3f}]")
    print(f"  稀疏度: {(data == 0).mean():.2%}")
    print(f"  细胞类型数: {len(np.unique(cluster_labels))}")
    
    # 估算显存
    mem_estimate = (data.shape[0] * data.shape[1] * 4) / 1e9  # float32
    print(f"  数据显存占用估计: {mem_estimate:.2f} GB")
    
    return data, gene_names, cluster_labels, cell_types, adata_hvg


def create_synthetic_grn_ground_truth(gene_names, data, top_tf_genes=30):
    """创建合成GRN金标准 (4050版本，更小规模)"""
    N = len(gene_names)
    
    # 基于皮尔逊相关系数
    corr_matrix = np.corrcoef(data.T)
    
    gt_adj = np.zeros((N, N))
    
    # 筛选强相关
    for i in range(N):
        top_indices = np.argsort(np.abs(corr_matrix[i]))[-15:]
        for j in top_indices:
            if i != j and np.abs(corr_matrix[i, j]) > 0.35:
                gt_adj[i, j] = 1
    
    print(f"\n合成GRN金标准:")
    print(f"  总边数: {gt_adj.sum():.0f}")
    print(f"  密度: {gt_adj.mean():.4f}")
    
    return gt_adj


# ============================================================================
# 4050优化的模型配置
# ============================================================================

class NanoEvoformerConfig4050:
    """RTX 4050优化的配置类"""
    
    def __init__(self, num_genes=1024):
        self.num_genes = num_genes
        self.batch_size = CONFIG_4050['batch_size']
        self.d_model = CONFIG_4050['d_model']
        self.d_pair = CONFIG_4050['d_pair']
        self.num_blocks = CONFIG_4050['num_blocks']
        self.num_heads = CONFIG_4050['num_heads']
        self.ffn_expansion = CONFIG_4050['ffn_expansion']
        self.triangle_c_mid = CONFIG_4050['triangle_c_mid']
        self.dropout = CONFIG_4050['dropout']
        
        self.learning_rate = CONFIG_4050['learning_rate']
        self.weight_decay = CONFIG_4050['weight_decay']
        self.warmup_steps = CONFIG_4050['warmup_steps']
        self.max_grad_norm = CONFIG_4050['max_grad_norm']
        
        self.lambda_sparse = CONFIG_4050['lambda_sparse']
        self.lambda_cons = CONFIG_4050['lambda_cons']
        
        self.knn_k = CONFIG_4050['knn_k']
        self.pca_dim = CONFIG_4050['pca_dim']
        
        self.use_bf16 = CONFIG_4050['use_bf16']
        self.use_checkpointing = CONFIG_4050['use_checkpointing']
        self.device = 'cuda'


# ============================================================================
# 评估函数 (4050优化版)
# ============================================================================

def evaluate_denoising(model, data, config, device='cuda'):
    """评估去噪与重建能力 (4050优化版)"""
    from nano_evoformer.data import DynamicMasking
    
    print(f"\n{'='*60}")
    print("评估1: 去噪与重建能力")
    print(f"{'='*60}")
    
    model.eval()
    masking = DynamicMasking(base_mask_ratio=config['mask_ratio_eval'])
    
    n_samples = min(config['num_eval_samples'], len(data))
    indices = np.random.choice(len(data), n_samples, replace=False)
    
    all_mse = []
    all_pcc = []
    all_mae = []
    all_pred = []
    all_target = []
    
    batch_size = config['batch_size']
    clear_interval = config.get('clear_cache_interval', 10)
    
    with torch.no_grad():
        for batch_idx, i in enumerate(range(0, n_samples, batch_size)):
            batch_indices = indices[i:i+batch_size]
            if len(batch_indices) < 2:
                continue
            
            batch_data = data[batch_indices]
            batch_tensor = torch.from_numpy(batch_data).float().to(device)
            
            masked_input, target, mask = masking(batch_tensor)
            
            # 使用autocast减少显存
            with torch.cuda.amp.autocast(enabled=config['use_bf16']):
                outputs = model(masked_input)
                pred = outputs['expr_pred']
            
            mask_bool = mask.bool()
            pred_masked = pred[mask_bool]
            target_masked = target[mask_bool]
            
            if len(pred_masked) > 0:
                mse = F.mse_loss(pred_masked, target_masked).item()
                mae = F.l1_loss(pred_masked, target_masked).item()
                
                pred_np = pred_masked.cpu().numpy()
                target_np = target_masked.cpu().numpy()
                if len(pred_np) > 2:
                    pcc, _ = stats.pearsonr(pred_np, target_np)
                else:
                    pcc = 0
                
                all_mse.append(mse)
                all_pcc.append(pcc)
                all_mae.append(mae)
                
                all_pred.extend(pred_np.tolist())
                all_target.extend(target_np.tolist())
            
            # 定期清理显存
            if batch_idx % clear_interval == 0:
                clear_gpu_memory()
    
    results = {
        'mse_mean': np.mean(all_mse),
        'mse_std': np.std(all_mse),
        'pcc_mean': np.mean(all_pcc),
        'pcc_std': np.std(all_pcc),
        'mae_mean': np.mean(all_mae),
        'mae_std': np.std(all_mae),
        'predictions': np.array(all_pred),
        'targets': np.array(all_target)
    }
    
    print(f"\n去噪性能指标:")
    print(f"  MSE: {results['mse_mean']:.4f} ± {results['mse_std']:.4f}")
    print(f"  PCC: {results['pcc_mean']:.4f} ± {results['pcc_std']:.4f}")
    print(f"  MAE: {results['mae_mean']:.4f} ± {results['mae_std']:.4f}")
    
    clear_gpu_memory()
    return results


def evaluate_grn_consistency(model, data, gene_names, gt_adj, config, device='cuda'):
    """评估调控网络一致性 (4050优化版)"""
    print(f"\n{'='*60}")
    print("评估2: 调控网络一致性")
    print(f"{'='*60}")
    
    model.eval()
    clear_gpu_memory()
    
    # 使用较小的样本量
    n_samples = min(100, len(data))
    indices = np.random.choice(len(data), n_samples, replace=False)
    batch_data = data[indices]
    batch_tensor = torch.from_numpy(batch_data).float().to(device)
    
    with torch.no_grad():
        with torch.cuda.amp.autocast(enabled=config['use_bf16']):
            outputs = model(batch_tensor)
            grn_pred = outputs['grn_pred'].cpu().numpy()
    
    clear_gpu_memory()
    
    y_true = gt_adj.flatten()
    y_scores = grn_pred.flatten()
    
    auroc = roc_auc_score(y_true, y_scores)
    auprc = average_precision_score(y_true, y_scores)
    
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    
    # Precision@K
    k_values = [50, 100, 200, 500]
    precision_at_k = {}
    sorted_indices = np.argsort(y_scores)[::-1]
    
    for k in k_values:
        top_k_indices = sorted_indices[:k]
        precision_at_k[f'P@{k}'] = y_true[top_k_indices].mean()
    
    threshold = config['grn_threshold']
    num_edges = (grn_pred > threshold).sum()
    sparsity = 1 - num_edges / grn_pred.size
    
    results = {
        'auroc': auroc,
        'auprc': auprc,
        'precision_at_k': precision_at_k,
        'fpr': fpr,
        'tpr': tpr,
        'precision': precision,
        'recall': recall,
        'grn_pred': grn_pred,
        'num_edges': int(num_edges),
        'sparsity': sparsity
    }
    
    print(f"\nGRN评估指标:")
    print(f"  AUROC: {auroc:.4f}")
    print(f"  AUPRC: {auprc:.4f}")
    for k, v in precision_at_k.items():
        print(f"  {k}: {v:.4f}")
    
    return results


def evaluate_downstream_tasks(model, data, cluster_labels, cell_types, config, device='cuda'):
    """评估下游任务性能 (4050优化版)"""
    print(f"\n{'='*60}")
    print("评估3: 下游任务基准测试")
    print(f"{'='*60}")
    
    model.eval()
    clear_gpu_memory()
    
    n_samples = min(config['num_eval_samples'], len(data))
    indices = np.random.choice(len(data), n_samples, replace=False)
    batch_data = data[indices]
    batch_labels = cluster_labels[indices]
    
    # 分批处理以节省显存
    batch_size = config['batch_size']
    denoised_list = []
    
    with torch.no_grad():
        for i in range(0, len(batch_data), batch_size):
            batch = torch.from_numpy(batch_data[i:i+batch_size]).float().to(device)
            with torch.cuda.amp.autocast(enabled=config['use_bf16']):
                outputs = model(batch)
                denoised_list.append(outputs['expr_pred'].cpu().numpy())
            clear_gpu_memory()
    
    denoised = np.vstack(denoised_list)
    
    # PCA降维
    pca = PCA(n_components=min(30, batch_data.shape[1]))
    
    original_pca = pca.fit_transform(batch_data)
    denoised_pca = pca.fit_transform(denoised)
    
    n_clusters = len(np.unique(batch_labels))
    
    kmeans_orig = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    pred_labels_orig = kmeans_orig.fit_predict(original_pca)
    
    kmeans_denoised = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    pred_labels_denoised = kmeans_denoised.fit_predict(denoised_pca)
    
    results = {
        'original': {
            'silhouette': silhouette_score(original_pca, batch_labels),
            'ari': adjusted_rand_score(batch_labels, pred_labels_orig),
            'nmi': normalized_mutual_info_score(batch_labels, pred_labels_orig),
            'pca': original_pca
        },
        'denoised': {
            'silhouette': silhouette_score(denoised_pca, batch_labels),
            'ari': adjusted_rand_score(batch_labels, pred_labels_denoised),
            'nmi': normalized_mutual_info_score(batch_labels, pred_labels_denoised),
            'pca': denoised_pca
        },
        'labels': batch_labels,
        'n_clusters': n_clusters
    }
    
    improvement = {
        'silhouette': (results['denoised']['silhouette'] - results['original']['silhouette']) / abs(results['original']['silhouette']) * 100,
        'ari': (results['denoised']['ari'] - results['original']['ari']) / max(abs(results['original']['ari']), 0.01) * 100,
        'nmi': (results['denoised']['nmi'] - results['original']['nmi']) / max(abs(results['original']['nmi']), 0.01) * 100
    }
    results['improvement'] = improvement
    
    print(f"\n聚类性能对比:")
    print(f"  原始数据 Silhouette: {results['original']['silhouette']:.4f}")
    print(f"  去噪后 Silhouette: {results['denoised']['silhouette']:.4f}")
    print(f"  改进: {improvement['silhouette']:+.1f}%")
    
    return results


# ============================================================================
# 可视化函数 (与4090版本相同，此处简化)
# ============================================================================

def plot_all_results(denoising_results, grn_results, downstream_results, output_dir):
    """生成所有图表"""
    
    # 1. 去噪结果
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    ax = axes[0, 0]
    pred = denoising_results['predictions'][:3000]
    target = denoising_results['targets'][:3000]
    ax.scatter(target, pred, alpha=0.3, s=1, c='steelblue')
    ax.plot([0, max(target)], [0, max(target)], 'r--', linewidth=2)
    ax.set_xlabel('True Expression')
    ax.set_ylabel('Predicted Expression')
    ax.set_title(f'Reconstruction (PCC = {denoising_results["pcc_mean"]:.4f})')
    
    ax = axes[0, 1]
    residuals = denoising_results['predictions'] - denoising_results['targets']
    ax.hist(residuals, bins=50, color='steelblue', alpha=0.7)
    ax.axvline(x=0, color='r', linestyle='--')
    ax.set_xlabel('Prediction Error')
    ax.set_ylabel('Frequency')
    ax.set_title(f'Residual Distribution (MAE = {denoising_results["mae_mean"]:.4f})')
    
    ax = axes[1, 0]
    ax.plot(grn_results['fpr'], grn_results['tpr'], color='steelblue', linewidth=2)
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set_xlabel('FPR')
    ax.set_ylabel('TPR')
    ax.set_title(f'ROC Curve (AUC = {grn_results["auroc"]:.4f})')
    
    ax = axes[1, 1]
    ax.plot(grn_results['recall'], grn_results['precision'], color='coral', linewidth=2)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(f'PR Curve (AUC = {grn_results["auprc"]:.4f})')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'evaluation_part1.png', bbox_inches='tight')
    plt.savefig(output_dir / 'evaluation_part1.pdf', bbox_inches='tight')
    plt.close()
    
    # 2. 下游任务结果
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    ax = axes[0, 0]
    ax.scatter(downstream_results['original']['pca'][:, 0],
               downstream_results['original']['pca'][:, 1],
               c=downstream_results['labels'], cmap='tab20', s=10, alpha=0.7)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title(f'Original (Silhouette = {downstream_results["original"]["silhouette"]:.4f})')
    
    ax = axes[0, 1]
    ax.scatter(downstream_results['denoised']['pca'][:, 0],
               downstream_results['denoised']['pca'][:, 1],
               c=downstream_results['labels'], cmap='tab20', s=10, alpha=0.7)
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.set_title(f'Denoised (Silhouette = {downstream_results["denoised"]["silhouette"]:.4f})')
    
    ax = axes[1, 0]
    metrics = ['Silhouette', 'ARI', 'NMI']
    orig = [downstream_results['original']['silhouette'],
            downstream_results['original']['ari'],
            downstream_results['original']['nmi']]
    denoised = [downstream_results['denoised']['silhouette'],
                downstream_results['denoised']['ari'],
                downstream_results['denoised']['nmi']]
    x = np.arange(len(metrics))
    width = 0.35
    ax.bar(x - width/2, orig, width, label='Original', color='#FF6B6B')
    ax.bar(x + width/2, denoised, width, label='Denoised', color='#4ECDC4')
    ax.set_ylabel('Score')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_title('Clustering Performance')
    
    ax = axes[1, 1]
    n_show = min(50, grn_results['grn_pred'].shape[0])
    im = ax.imshow(grn_results['grn_pred'][:n_show, :n_show], cmap='RdBu_r', vmin=0, vmax=1)
    ax.set_xlabel('Target Gene')
    ax.set_ylabel('Source Gene')
    ax.set_title('Predicted GRN')
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'evaluation_part2.png', bbox_inches='tight')
    plt.savefig(output_dir / 'evaluation_part2.pdf', bbox_inches='tight')
    plt.close()
    
    # 3. 汇总图
    fig = plt.figure(figsize=(14, 10))
    
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
    
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(target[:2000], pred[:2000], alpha=0.2, s=1, c='steelblue')
    ax1.plot([0, max(target)], [0, max(target)], 'r--')
    ax1.set_xlabel('True')
    ax1.set_ylabel('Predicted')
    ax1.set_title(f'A. Reconstruction\nPCC={denoising_results["pcc_mean"]:.3f}')
    
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(grn_results['fpr'], grn_results['tpr'], 'b-', linewidth=2)
    ax2.plot([0, 1], [0, 1], 'k--')
    ax2.set_xlabel('FPR')
    ax2.set_ylabel('TPR')
    ax2.set_title(f'B. ROC\nAUC={grn_results["auroc"]:.3f}')
    
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(grn_results['recall'], grn_results['precision'], 'r-', linewidth=2)
    ax3.set_xlabel('Recall')
    ax3.set_ylabel('Precision')
    ax3.set_title(f'C. PR\nAUC={grn_results["auprc"]:.3f}')
    
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.scatter(downstream_results['original']['pca'][:, 0],
                downstream_results['original']['pca'][:, 1],
                c=downstream_results['labels'], cmap='tab20', s=5, alpha=0.6)
    ax4.set_title(f'D. Original\nSil={downstream_results["original"]["silhouette"]:.3f}')
    
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.scatter(downstream_results['denoised']['pca'][:, 0],
                downstream_results['denoised']['pca'][:, 1],
                c=downstream_results['labels'], cmap='tab20', s=5, alpha=0.6)
    ax5.set_title(f'E. Denoised\nSil={downstream_results["denoised"]["silhouette"]:.3f}')
    
    ax6 = fig.add_subplot(gs[1, 2])
    n_show = min(40, grn_results['grn_pred'].shape[0])
    ax6.imshow(grn_results['grn_pred'][:n_show, :n_show], cmap='RdBu_r', vmin=0, vmax=1)
    ax6.set_title('F. GRN Matrix')
    
    plt.suptitle('Nano-Evoformer Results (RTX 4050 Lite)', fontsize=14, fontweight='bold')
    plt.savefig(output_dir / 'paper_summary_4050.png', bbox_inches='tight', dpi=300)
    plt.savefig(output_dir / 'paper_summary_4050.pdf', bbox_inches='tight')
    plt.close()
    
    print(f"  保存图表到: {output_dir}")


# ============================================================================
# 主函数
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Nano-Evoformer 实验评估 (RTX 4050轻量版)')
    parser.add_argument('--data-path', type=str,
                        default='data/pbmc3k_raw.h5ad',
                        help='H5AD数据文件路径')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='模型检查点路径')
    parser.add_argument('--output-dir', type=str, default='results/4050',
                        help='输出目录')
    parser.add_argument('--epochs', type=int, default=20,
                        help='训练轮数')
    parser.add_argument('--device', type=str, default='cuda',
                        help='计算设备')
    parser.add_argument('--max-cells', type=int, default=8000,
                        help='最大细胞数')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    print("╔" + "═"*58 + "╗")
    print("║" + " Nano-Evoformer 实验评估 (RTX 4050 Lite) ".center(58) + "║")
    print("╚" + "═"*58 + "╝")
    print(f"\n配置: RTX 4050 轻量版 (6GB VRAM优化)")
    print(f"输出目录: {output_dir}")
    
    # GPU检查
    if args.device == 'cuda':
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"显存: {total_mem:.1f} GB")
            
            if total_mem < 8:
                print("⚠️  检测到低显存GPU，使用最小化配置")
                CONFIG_4050['batch_size'] = 16
                CONFIG_4050['knn_k'] = 15  # batch_size - 1
                CONFIG_4050['num_eval_samples'] = 200
        else:
            print("警告: CUDA不可用，使用CPU")
            args.device = 'cpu'
    
    # 加载数据
    data, gene_names, cluster_labels, cell_types, adata = load_h5ad_data(
        args.data_path,
        n_top_genes=CONFIG_4050['num_genes'],
        max_cells=args.max_cells
    )
    
    # GRN金标准
    gt_adj = create_synthetic_grn_ground_truth(gene_names, data)
    
    # 加载或训练模型
    from nano_evoformer import NanoEvoformer, NanoEvoformerConfig
    
    # 使用4050优化配置
    config = NanoEvoformerConfig(
        num_genes=data.shape[1],
        batch_size=CONFIG_4050['batch_size'],
        d_model=CONFIG_4050['d_model'],
        d_pair=CONFIG_4050['d_pair'],
        num_blocks=CONFIG_4050['num_blocks'],
        num_heads=CONFIG_4050['num_heads'],
        ffn_expansion=CONFIG_4050['ffn_expansion'],
        triangle_c_mid=CONFIG_4050['triangle_c_mid'],
        dropout=CONFIG_4050['dropout'],
        knn_k=CONFIG_4050['knn_k'],
        use_bf16=CONFIG_4050['use_bf16'],
        use_checkpointing=CONFIG_4050['use_checkpointing'],
        device=args.device
    )
    
    if args.checkpoint and Path(args.checkpoint).exists():
        print(f"\n加载预训练模型: {args.checkpoint}")
        model = NanoEvoformer.from_pretrained(args.checkpoint, config)
    else:
        print(f"\n训练新模型 ({args.epochs} epochs)...")
        
        from nano_evoformer.trainer import Trainer
        from nano_evoformer.data import HomologousSampler, SingleCellDataset, DynamicMasking
        from torch.utils.data import DataLoader
        
        sampler = HomologousSampler(
            data=data,
            k=CONFIG_4050['knn_k'],
            pca_dim=CONFIG_4050['pca_dim'],
            use_gpu=(args.device == 'cuda'),
            cluster_labels=cluster_labels
        )
        
        masking = DynamicMasking(base_mask_ratio=0.15, expression_weighted=True)
        dataset = SingleCellDataset(data=data, sampler=sampler, masking=masking, gene_names=gene_names)
        
        train_loader = DataLoader(
            dataset, batch_size=1,
            sampler=sampler.get_sampler(),
            num_workers=0, pin_memory=True
        )
        
        model = NanoEvoformer(config)
        trainer = Trainer(model, config, device=args.device)
        
        # 训练
        trainer.train(
            train_loader=train_loader,
            num_epochs=args.epochs,
            save_dir=str(output_dir / 'checkpoints'),
            save_interval=10,
            log_interval=50
        )
    
    model = model.to(args.device)
    model.eval()
    clear_gpu_memory()
    
    # ==================== 评估 ====================
    denoising_results = evaluate_denoising(model, data, CONFIG_4050, args.device)
    grn_results = evaluate_grn_consistency(model, data, gene_names, gt_adj, CONFIG_4050, args.device)
    downstream_results = evaluate_downstream_tasks(model, data, cluster_labels, cell_types, CONFIG_4050, args.device)
    
    # ==================== 可视化 ====================
    print(f"\n{'='*60}")
    print("生成可视化图表")
    print(f"{'='*60}")
    
    plot_all_results(denoising_results, grn_results, downstream_results, output_dir)
    
    # ==================== 保存结果 ====================
    summary = {
        'timestamp': timestamp,
        'config': CONFIG_4050,
        'hardware': 'RTX 4050 (6GB)',
        'data_info': {
            'num_cells': len(data),
            'num_genes': data.shape[1]
        },
        'denoising': {
            'mse': float(denoising_results['mse_mean']),
            'pcc': float(denoising_results['pcc_mean']),
            'mae': float(denoising_results['mae_mean'])
        },
        'grn': {
            'auroc': float(grn_results['auroc']),
            'auprc': float(grn_results['auprc']),
            'precision_at_k': {k: float(v) for k, v in grn_results['precision_at_k'].items()}
        },
        'downstream': {
            'original_silhouette': float(downstream_results['original']['silhouette']),
            'denoised_silhouette': float(downstream_results['denoised']['silhouette']),
            'improvement': {k: float(v) for k, v in downstream_results['improvement'].items()}
        }
    }
    
    with open(output_dir / 'experiment_results_4050.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    # CSV表格
    metrics_df = pd.DataFrame({
        'Metric': ['MSE', 'PCC', 'MAE', 'AUROC', 'AUPRC',
                   'Silhouette (Orig)', 'Silhouette (Denoised)', 'Improvement'],
        'Value': [
            f"{denoising_results['mse_mean']:.4f}",
            f"{denoising_results['pcc_mean']:.4f}",
            f"{denoising_results['mae_mean']:.4f}",
            f"{grn_results['auroc']:.4f}",
            f"{grn_results['auprc']:.4f}",
            f"{downstream_results['original']['silhouette']:.4f}",
            f"{downstream_results['denoised']['silhouette']:.4f}",
            f"{downstream_results['improvement']['silhouette']:+.1f}%"
        ]
    })
    metrics_df.to_csv(output_dir / 'metrics_summary_4050.csv', index=False)
    
    # 打印汇总
    print(f"\n{'='*60}")
    print("实验完成! (RTX 4050 Lite)")
    print(f"{'='*60}")
    
    print(f"\n📊 去噪能力: MSE={denoising_results['mse_mean']:.4f}, PCC={denoising_results['pcc_mean']:.4f}")
    print(f"🔗 GRN推断: AUROC={grn_results['auroc']:.4f}, AUPRC={grn_results['auprc']:.4f}")
    print(f"📈 下游任务改进: Silhouette {downstream_results['improvement']['silhouette']:+.1f}%")
    print(f"\n📁 结果保存在: {output_dir}")


if __name__ == "__main__":
    main()
