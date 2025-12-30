"""
Nano-Evoformer 推理示例

演示如何使用训练好的模型进行:
1. 表达量去噪/填充
2. GRN推断
3. 虚拟基因敲除
"""

import sys
sys.path.append('..')

import torch
import numpy as np
from nano_evoformer import NanoEvoformer, NanoEvoformerConfig
from nano_evoformer.utils import (
    find_hub_genes,
    export_grn_to_networkx,
    print_gpu_memory
)


def main():
    print("="*60)
    print("Nano-Evoformer Inference Example")
    print("="*60)
    
    # 检查设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # ========== 加载模型 ==========
    print("\n[1/4] Loading model...")
    
    config = NanoEvoformerConfig(
        num_genes=2048,
        batch_size=64,
        use_checkpointing=False  # 推理时不需要
    )
    
    model = NanoEvoformer(config)
    model = model.to(device)
    model.eval()
    
    # 如果有预训练权重
    # model = NanoEvoformer.from_pretrained("./checkpoints/best_model.pt", config)
    
    if device == "cuda":
        print_gpu_memory()
    
    # ========== 准备输入数据 ==========
    print("\n[2/4] Preparing input data...")
    
    # 模拟输入 (实际使用时替换为真实数据)
    # Log1p标准化的表达矩阵 [B=64, N=2048]
    x = torch.abs(torch.randn(64, 2048)) * 2  # 模拟表达值
    x = torch.log1p(x)
    x = x.to(device)
    
    print(f"Input shape: {x.shape}")
    print(f"Input range: [{x.min():.2f}, {x.max():.2f}]")
    
    # ========== 推理 ==========
    print("\n[3/4] Running inference...")
    
    with torch.no_grad():
        outputs = model(x, return_intermediates=True)
    
    expr_pred = outputs['expr_pred']
    grn_pred = outputs['grn_pred']
    
    print(f"\nOutput shapes:")
    print(f"  Expression: {expr_pred.shape}")
    print(f"  GRN matrix: {grn_pred.shape}")
    
    # ========== 分析结果 ==========
    print("\n[4/4] Analyzing results...")
    
    # --- 表达量统计 ---
    print("\n📊 Expression Prediction:")
    print(f"  Range: [{expr_pred.min():.3f}, {expr_pred.max():.3f}]")
    print(f"  Mean: {expr_pred.mean():.3f}")
    print(f"  Std: {expr_pred.std():.3f}")
    
    # --- GRN统计 ---
    print("\n🔗 GRN Prediction:")
    print(f"  Range: [{grn_pred.min():.3f}, {grn_pred.max():.3f}]")
    print(f"  Mean: {grn_pred.mean():.3f}")
    
    # 稀疏度
    threshold = 0.1
    num_edges = (grn_pred > threshold).sum().item()
    total_possible = grn_pred.numel()
    sparsity = 1 - (num_edges / total_possible)
    print(f"  Edges (>{threshold}): {num_edges}")
    print(f"  Sparsity: {sparsity:.2%}")
    
    # --- Hub基因 ---
    print("\n🎯 Hub Genes (Top 10 by out-degree):")
    gene_names = [f"Gene_{i}" for i in range(2048)]  # 实际使用时替换
    hub_genes = find_hub_genes(grn_pred, gene_names, top_k=10, threshold=0.1)
    
    for i, (gene, degree) in enumerate(hub_genes, 1):
        print(f"  {i}. {gene}: {degree:.0f} targets")
    
    # ========== 虚拟基因敲除 ==========
    print("\n🧬 Virtual Gene Knockout:")
    
    # 选择一个基因进行敲除
    target_gene = 0  # Gene_0
    
    delta = model.predict_perturbation(
        x,
        target_gene_idx=target_gene,
        perturb_value=0.0  # 敲除
    )
    
    # 分析影响
    mean_effect = delta.abs().mean(dim=0)
    top_affected = mean_effect.argsort(descending=True)[:10]
    
    print(f"\n  Knocking out Gene_{target_gene}:")
    print(f"  Top 10 affected genes:")
    for i, idx in enumerate(top_affected, 1):
        effect = mean_effect[idx].item()
        print(f"    {i}. Gene_{idx.item()}: Δ = {effect:.4f}")
    
    # ========== 导出GRN (可选) ==========
    print("\n📁 Export options:")
    print("  - GRN can be exported to NetworkX using export_grn_to_networkx()")
    print("  - Example: G = export_grn_to_networkx(grn_pred, gene_names, threshold=0.1)")
    
    # 实际导出示例 (需要networkx)
    try:
        G = export_grn_to_networkx(grn_pred, gene_names, threshold=0.2)
        print(f"\n  NetworkX Graph created:")
        print(f"    Nodes: {G.number_of_nodes()}")
        print(f"    Edges: {G.number_of_edges()}")
    except ImportError:
        print("  (networkx not installed)")
    
    print("\n" + "="*60)
    print("Inference completed!")
    print("="*60)


if __name__ == "__main__":
    main()
