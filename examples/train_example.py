"""
Nano-Evoformer 训练示例

演示如何在模拟数据上训练模型
实际使用时请替换为真实的scRNA-seq数据
"""

import sys
sys.path.append('..')

import torch
import numpy as np
from nano_evoformer import (
    NanoEvoformer,
    NanoEvoformerConfig,
    Trainer
)
from nano_evoformer.data import (
    SingleCellDataset,
    HomologousSampler,
    DynamicMasking
)
from torch.utils.data import DataLoader


def generate_synthetic_data(
    num_cells: int = 5000,
    num_genes: int = 2048,
    num_clusters: int = 5,
    seed: int = 42
):
    """
    生成模拟单细胞数据
    
    创建具有簇结构的合成表达矩阵
    """
    np.random.seed(seed)
    
    # 分配细胞到簇
    cluster_labels = np.random.randint(0, num_clusters, num_cells)
    
    # 为每个簇生成特征
    cluster_centers = np.random.randn(num_clusters, num_genes) * 2
    
    # 生成数据
    data = np.zeros((num_cells, num_genes), dtype=np.float32)
    for i in range(num_cells):
        cluster = cluster_labels[i]
        # 基础表达 + 噪声
        data[i] = cluster_centers[cluster] + np.random.randn(num_genes) * 0.5
    
    # Log1p变换并确保非负
    data = np.maximum(data, 0)
    data = np.log1p(data)
    
    # 添加Dropout (模拟真实scRNA-seq的稀疏性)
    dropout_mask = np.random.random((num_cells, num_genes)) < 0.3
    data[dropout_mask] = 0
    
    print(f"Generated synthetic data: {data.shape}")
    print(f"Sparsity: {(data == 0).mean():.2%}")
    
    return data.astype(np.float32), cluster_labels


def main():
    # ========== 配置 ==========
    print("="*60)
    print("Nano-Evoformer Training Example")
    print("="*60)
    
    # 检查GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # ========== 生成模拟数据 ==========
    print("\n[1/4] Generating synthetic data...")
    data, cluster_labels = generate_synthetic_data(
        num_cells=2000,  # 较小的数据集用于演示
        num_genes=2048,
        num_clusters=5
    )
    
    # ========== 创建数据加载器 ==========
    print("\n[2/4] Creating data loader...")
    
    # 同源采样器
    sampler = HomologousSampler(
        data=data,
        k=63,
        pca_dim=50,
        use_gpu=(device == "cuda"),
        cluster_labels=cluster_labels
    )
    
    # 动态掩码
    masking = DynamicMasking(
        base_mask_ratio=0.15,
        expression_weighted=True
    )
    
    # 数据集
    dataset = SingleCellDataset(
        data=data,
        sampler=sampler,
        masking=masking
    )
    
    # DataLoader
    train_loader = DataLoader(
        dataset,
        batch_size=1,  # 每个样本已经是批次
        sampler=sampler.get_sampler(),
        num_workers=0,
        pin_memory=True
    )
    
    print(f"Number of training samples: {len(dataset)}")
    
    # ========== 创建模型 ==========
    print("\n[3/4] Creating model...")
    
    config = NanoEvoformerConfig(
        num_genes=2048,
        batch_size=64,
        d_model=64,
        d_pair=16,
        num_blocks=3,
        num_heads=4,
        dropout=0.1,
        use_bf16=True,
        use_checkpointing=True,
        learning_rate=1e-4,
        warmup_steps=100,  # 较小的warmup用于演示
        lambda_sparse=0.01,
        lambda_cons=0.1
    )
    
    model = NanoEvoformer(config)
    
    # ========== 训练 ==========
    print("\n[4/4] Starting training...")
    
    trainer = Trainer(model, config, device=device)
    
    # 短训练用于演示
    trainer.train(
        train_loader=train_loader,
        num_epochs=5,  # 演示用，实际训练应增加
        save_dir="./checkpoints",
        save_interval=2,
        log_interval=10
    )
    
    # ========== 验证 ==========
    print("\n" + "="*60)
    print("Training completed! Evaluating...")
    print("="*60)
    
    # 评估
    eval_losses = trainer.evaluate(train_loader)
    print(f"\nEvaluation Results:")
    print(f"  Total Loss: {eval_losses['total']:.4f}")
    print(f"  Recon Loss: {eval_losses['recon']:.4f}")
    print(f"  Sparse Loss: {eval_losses['sparse']:.4f}")
    print(f"  Cons Loss: {eval_losses['cons']:.4f}")
    
    # GRN稀疏度统计
    sparsity_stats = trainer.get_sparsity_stats(train_loader)
    print(f"\nGRN Sparsity Stats:")
    print(f"  Sparsity: {sparsity_stats['sparsity']:.2%}")
    print(f"  Mean value: {sparsity_stats['mean_value']:.4f}")
    print(f"  Num edges (>0.1): {sparsity_stats['num_edges']}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
