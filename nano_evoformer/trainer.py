"""
训练器实现
- 支持混合精度训练 (BF16)
- 梯度裁剪
- 学习率调度 (Warmup + Cosine Decay)
- 课程学习
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.amp import autocast
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader
from typing import Optional, Dict, Callable
import math
import time
from pathlib import Path

from .model import NanoEvoformer
from .config import NanoEvoformerConfig
from .loss import NanoEvoformerLoss


def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1
):
    """
    创建带Warmup的余弦退火学习率调度器
    
    Args:
        optimizer: 优化器
        num_warmup_steps: 预热步数
        num_training_steps: 总训练步数
        min_lr_ratio: 最小学习率比例
    """
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            # 线性预热
            return float(current_step) / float(max(1, num_warmup_steps))
        
        # 余弦退火
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
    return LambdaLR(optimizer, lr_lambda)


class Trainer:
    """
    Nano-Evoformer 训练器
    
    特性:
    - BF16混合精度训练
    - 梯度检查点
    - 梯度裁剪
    - 课程掩码策略
    - 稳定性监控
    """
    
    def __init__(
        self,
        model: NanoEvoformer,
        config: Optional[NanoEvoformerConfig] = None,
        device: str = "cuda"
    ):
        self.model = model
        self.config = config or NanoEvoformerConfig()
        self.device = device
        
        # 移动模型到设备
        self.model = self.model.to(device)
        
        # 损失函数
        self.criterion = NanoEvoformerLoss(
            lambda_sparse=self.config.lambda_sparse,
            lambda_cons=self.config.lambda_cons
        )
        
        # 优化器
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.999)
        )
        
        # 混合精度
        self.use_bf16 = self.config.use_bf16 and torch.cuda.is_bf16_supported()
        self.scaler = GradScaler() if not self.use_bf16 else None
        
        # 训练状态
        self.global_step = 0
        self.current_epoch = 0
        self.best_loss = float('inf')
        
        # 日志
        self.history = {
            'train_loss': [],
            'recon_loss': [],
            'sparse_loss': [],
            'cons_loss': [],
            'grad_norm': [],
            'learning_rate': []
        }
    
    def setup_scheduler(self, num_training_steps: int):
        """设置学习率调度器"""
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.config.warmup_steps,
            num_training_steps=num_training_steps
        )
    
    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        单步训练
        
        Args:
            batch: 数据批次
        
        Returns:
            losses: 损失字典
        """
        self.model.train()
        
        # 移动数据到设备
        input_data = batch['input'].squeeze(0).to(self.device)  # [B, N]
        target = batch['target'].squeeze(0).to(self.device)
        mask = batch['mask'].squeeze(0).to(self.device)
        
        self.optimizer.zero_grad()
        
        # 混合精度前向传播
        dtype = torch.bfloat16 if self.use_bf16 else torch.float16
        
        with autocast('cuda', dtype=dtype):
            outputs = self.model(input_data)
            losses = self.criterion(outputs, target, mask)
            loss = losses['total']
        
        # 反向传播
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
        else:
            loss.backward()
        
        # 梯度裁剪
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), 
            self.config.max_grad_norm
        )
        
        # 优化器步骤
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        
        # 学习率调度
        if hasattr(self, 'scheduler'):
            self.scheduler.step()
        
        self.global_step += 1
        
        # 返回损失值
        return {
            'total': loss.item(),
            'recon': losses['recon'].item(),
            'sparse': losses['sparse'].item(),
            'cons': losses['cons'].item(),
            'grad_norm': grad_norm.item()
        }
    
    def train_epoch(
        self, 
        dataloader: DataLoader,
        epoch: int,
        log_interval: int = 10
    ) -> Dict[str, float]:
        """
        训练一个epoch
        
        Args:
            dataloader: 数据加载器
            epoch: 当前epoch
            log_interval: 日志打印间隔
        
        Returns:
            avg_losses: 平均损失
        """
        self.current_epoch = epoch
        
        # 更新数据集的epoch (用于课程学习)
        if hasattr(dataloader.dataset, 'set_epoch'):
            dataloader.dataset.set_epoch(epoch)
        
        epoch_losses = {
            'total': 0.0,
            'recon': 0.0,
            'sparse': 0.0,
            'cons': 0.0,
            'grad_norm': 0.0
        }
        num_batches = 0
        
        start_time = time.time()
        
        for batch_idx, batch in enumerate(dataloader):
            losses = self.train_step(batch)
            
            for key in epoch_losses:
                epoch_losses[key] += losses[key]
            num_batches += 1
            
            # 日志打印
            if (batch_idx + 1) % log_interval == 0:
                avg_loss = epoch_losses['total'] / num_batches
                lr = self.optimizer.param_groups[0]['lr']
                elapsed = time.time() - start_time
                
                print(f"Epoch {epoch} | Step {batch_idx + 1}/{len(dataloader)} | "
                      f"Loss: {losses['total']:.4f} | Avg: {avg_loss:.4f} | "
                      f"GradNorm: {losses['grad_norm']:.3f} | LR: {lr:.2e} | "
                      f"Time: {elapsed:.1f}s")
        
        # 计算平均损失
        for key in epoch_losses:
            epoch_losses[key] /= max(num_batches, 1)
        
        # 记录历史
        self.history['train_loss'].append(epoch_losses['total'])
        self.history['recon_loss'].append(epoch_losses['recon'])
        self.history['sparse_loss'].append(epoch_losses['sparse'])
        self.history['cons_loss'].append(epoch_losses['cons'])
        self.history['grad_norm'].append(epoch_losses['grad_norm'])
        self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
        
        return epoch_losses
    
    def train(
        self,
        train_loader: DataLoader,
        num_epochs: int,
        save_dir: Optional[str] = None,
        save_interval: int = 5,
        log_interval: int = 10
    ):
        """
        完整训练流程
        
        Args:
            train_loader: 训练数据加载器
            num_epochs: 训练轮数
            save_dir: 保存目录
            save_interval: 保存间隔(epoch)
            log_interval: 日志间隔(step)
        """
        # 设置学习率调度器
        num_training_steps = len(train_loader) * num_epochs
        self.setup_scheduler(num_training_steps)
        
        print(f"Starting training for {num_epochs} epochs")
        print(f"Total training steps: {num_training_steps}")
        print(f"Warmup steps: {self.config.warmup_steps}")
        print(f"Using BF16: {self.use_bf16}")
        
        if save_dir:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)
        
        for epoch in range(num_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"{'='*60}")
            
            # 训练一个epoch
            epoch_losses = self.train_epoch(train_loader, epoch, log_interval)
            
            print(f"\nEpoch {epoch + 1} Summary:")
            print(f"  Total Loss: {epoch_losses['total']:.4f}")
            print(f"  Recon Loss: {epoch_losses['recon']:.4f}")
            print(f"  Sparse Loss: {epoch_losses['sparse']:.4f}")
            print(f"  Cons Loss: {epoch_losses['cons']:.4f}")
            
            # 保存检查点
            if save_dir and (epoch + 1) % save_interval == 0:
                self.save_checkpoint(save_path / f"checkpoint_epoch_{epoch + 1}.pt")
            
            # 保存最佳模型
            if epoch_losses['total'] < self.best_loss:
                self.best_loss = epoch_losses['total']
                if save_dir:
                    self.save_checkpoint(save_path / "best_model.pt")
                    print(f"  New best model saved!")
        
        print("\nTraining completed!")
        
        # 保存最终模型
        if save_dir:
            self.save_checkpoint(save_path / "final_model.pt")
    
    def save_checkpoint(self, path: str):
        """保存检查点"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step,
            'current_epoch': self.current_epoch,
            'best_loss': self.best_loss,
            'config': self.config,
            'history': self.history
        }
        
        if hasattr(self, 'scheduler'):
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint['global_step']
        self.current_epoch = checkpoint['current_epoch']
        self.best_loss = checkpoint['best_loss']
        self.history = checkpoint.get('history', self.history)
        
        if 'scheduler_state_dict' in checkpoint and hasattr(self, 'scheduler'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Checkpoint loaded from {path}")
        print(f"Resuming from epoch {self.current_epoch}, step {self.global_step}")
    
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        评估模型
        
        Args:
            dataloader: 评估数据加载器
        
        Returns:
            metrics: 评估指标
        """
        self.model.eval()
        
        total_losses = {
            'total': 0.0,
            'recon': 0.0,
            'sparse': 0.0,
            'cons': 0.0
        }
        num_batches = 0
        
        with torch.no_grad():
            for batch in dataloader:
                input_data = batch['input'].squeeze(0).to(self.device)
                target = batch['target'].squeeze(0).to(self.device)
                mask = batch['mask'].squeeze(0).to(self.device)
                
                outputs = self.model(input_data)
                losses = self.criterion(outputs, target, mask)
                
                for key in total_losses:
                    total_losses[key] += losses[key].item()
                num_batches += 1
        
        # 计算平均
        for key in total_losses:
            total_losses[key] /= max(num_batches, 1)
        
        return total_losses
    
    def get_sparsity_stats(self, dataloader: DataLoader, threshold: float = 0.1):
        """
        获取GRN稀疏度统计
        
        Args:
            dataloader: 数据加载器
            threshold: 阈值
        
        Returns:
            stats: 稀疏度统计
        """
        self.model.eval()
        
        all_grn_values = []
        
        with torch.no_grad():
            for batch in dataloader:
                input_data = batch['input'].squeeze(0).to(self.device)
                outputs = self.model(input_data)
                grn = outputs['grn_pred'].cpu()
                all_grn_values.append(grn)
                break  # 只用一个batch
        
        grn = all_grn_values[0]
        
        # 统计
        num_edges = (grn > threshold).sum().item()
        total_possible = grn.numel()
        sparsity = 1 - (num_edges / total_possible)
        
        return {
            'num_edges': num_edges,
            'total_possible': total_possible,
            'sparsity': sparsity,
            'mean_value': grn.mean().item(),
            'std_value': grn.std().item(),
            'max_value': grn.max().item(),
            'min_value': grn.min().item()
        }
