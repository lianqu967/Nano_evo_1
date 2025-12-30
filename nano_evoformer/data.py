"""
数据工程: 智能"动态同源"采样器设计
- HomologousSampler: KNN动态同源采样
- SingleCellDataset: 单细胞数据集
- DynamicMasking: 动态掩码策略
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import numpy as np
from typing import Optional, Dict, Tuple, List
import warnings

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    warnings.warn("faiss not installed. KNN sampling will use slower PyTorch implementation.")

try:
    import scanpy as sc
    SCANPY_AVAILABLE = True
except ImportError:
    SCANPY_AVAILABLE = False


class HomologousSampler:
    """
    动态同源采样器 (The Homologous Sampler)
    
    核心创新: 为每个细胞构建一个"进化上下文"
    强制把相似的细胞放在一起训练,激活横向注意力机制
    
    步骤:
    1. 全库索引构建 (Offline): Faiss IVF-PQ
    2. 加权锚点采样: 解决长尾问题
    3. 实时上下文检索: 获取K个邻居
    """
    
    def __init__(
        self,
        data: np.ndarray,
        k: int = 63,
        pca_dim: int = 50,
        use_gpu: bool = True,
        cluster_labels: Optional[np.ndarray] = None
    ):
        """
        Args:
            data: 表达矩阵 [num_cells, num_genes]
            k: 邻居数量
            pca_dim: PCA降维维度
            use_gpu: 是否使用GPU加速Faiss
            cluster_labels: 细胞簇标签 (用于加权采样)
        """
        self.data = data
        self.k = k
        self.pca_dim = pca_dim
        self.num_cells = data.shape[0]
        self.num_genes = data.shape[1]
        self.cluster_labels = cluster_labels
        
        # PCA降维
        self._fit_pca()
        
        # 构建Faiss索引
        if FAISS_AVAILABLE:
            self._build_faiss_index(use_gpu)
        else:
            self._build_torch_index()
        
        # 计算采样权重
        self._compute_sampling_weights()
    
    def _fit_pca(self):
        """PCA降维"""
        from sklearn.decomposition import PCA
        
        print(f"Fitting PCA with {self.pca_dim} components...")
        self.pca = PCA(n_components=min(self.pca_dim, self.num_genes, self.num_cells - 1))
        self.data_pca = self.pca.fit_transform(self.data)
        self.data_pca = self.data_pca.astype(np.float32)
        print(f"PCA explained variance ratio: {self.pca.explained_variance_ratio_.sum():.3f}")
    
    def _build_faiss_index(self, use_gpu: bool):
        """构建Faiss索引 (IVF-PQ)"""
        d = self.data_pca.shape[1]
        
        # 选择索引类型
        if self.num_cells < 10000:
            # 小数据集: 使用精确搜索
            self.index = faiss.IndexFlatL2(d)
        else:
            # 大数据集: 使用IVF-PQ近似搜索
            nlist = int(np.sqrt(self.num_cells))
            quantizer = faiss.IndexFlatL2(d)
            self.index = faiss.IndexIVFFlat(quantizer, d, nlist)
            self.index.train(self.data_pca)
        
        self.index.add(self.data_pca)
        
        # GPU加速
        if use_gpu and faiss.get_num_gpus() > 0:
            try:
                res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
                print("Faiss index moved to GPU")
            except Exception as e:
                print(f"Failed to move Faiss index to GPU: {e}")
        
        print(f"Faiss index built with {self.index.ntotal} vectors")
    
    def _build_torch_index(self):
        """使用PyTorch构建简单的KNN索引 (Fallback)"""
        self.data_pca_tensor = torch.from_numpy(self.data_pca)
        print("Using PyTorch-based KNN (slower than Faiss)")
    
    def _compute_sampling_weights(self):
        """计算加权采样概率 (解决长尾问题)"""
        if self.cluster_labels is not None:
            # 基于簇大小的逆权重
            unique_labels, counts = np.unique(self.cluster_labels, return_counts=True)
            label_to_count = dict(zip(unique_labels, counts))
            
            # P_sample ∝ 1 / sqrt(S_cluster)
            weights = np.array([
                1.0 / np.sqrt(label_to_count[label])
                for label in self.cluster_labels
            ])
        else:
            # 均匀采样
            weights = np.ones(self.num_cells)
        
        # 归一化
        self.sampling_weights = weights / weights.sum()
    
    def get_sampler(self) -> WeightedRandomSampler:
        """获取PyTorch采样器"""
        return WeightedRandomSampler(
            weights=self.sampling_weights,
            num_samples=len(self.sampling_weights),
            replacement=True
        )
    
    def get_neighbors(self, anchor_idx: int) -> np.ndarray:
        """
        获取锚点的K个邻居
        
        Args:
            anchor_idx: 锚点细胞索引
        
        Returns:
            neighbor_indices: [k] 邻居索引数组
        """
        anchor_vec = self.data_pca[anchor_idx:anchor_idx+1]
        
        if FAISS_AVAILABLE:
            # 搜索k+1个(包含自身)
            distances, indices = self.index.search(anchor_vec, self.k + 1)
            # 排除自身
            neighbor_indices = indices[0][indices[0] != anchor_idx][:self.k]
        else:
            # PyTorch fallback
            anchor_tensor = self.data_pca_tensor[anchor_idx:anchor_idx+1]
            distances = torch.cdist(anchor_tensor, self.data_pca_tensor)
            _, indices = distances.topk(self.k + 1, largest=False)
            neighbor_indices = indices[0][indices[0] != anchor_idx][:self.k].numpy()
        
        return neighbor_indices
    
    def get_batch(self, anchor_idx: int) -> np.ndarray:
        """
        获取完整的批次 (锚点 + 邻居)
        
        Args:
            anchor_idx: 锚点细胞索引
        
        Returns:
            batch_data: [k+1, num_genes] 批次数据
        """
        neighbor_indices = self.get_neighbors(anchor_idx)
        all_indices = np.concatenate([[anchor_idx], neighbor_indices])
        return self.data[all_indices]


class DynamicMasking:
    """
    动态掩码策略
    
    - 伯努利掩码: 每个非零元素有p概率被mask
    - 特殊保留: 高表达的"管家基因"不容易被mask
    """
    
    def __init__(
        self,
        base_mask_ratio: float = 0.15,
        expression_weighted: bool = True
    ):
        """
        Args:
            base_mask_ratio: 基础掩码比例
            expression_weighted: 是否根据表达量加权
        """
        self.base_mask_ratio = base_mask_ratio
        self.expression_weighted = expression_weighted
    
    def __call__(
        self, 
        x: torch.Tensor,
        epoch: Optional[int] = None,
        max_epochs: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        应用动态掩码
        
        Args:
            x: 输入表达矩阵 [B, N]
            epoch: 当前epoch (用于课程学习)
            max_epochs: 最大epoch数
        
        Returns:
            masked_x: 掩码后的输入 [B, N]
            target: 原始目标 [B, N]
            mask: 掩码矩阵 [B, N] (1=被mask)
        """
        B, N = x.shape
        device = x.device
        
        # 课程学习: 逐渐增加mask比例
        if epoch is not None and max_epochs is not None:
            # 从0.1线性增加到0.3
            mask_ratio = 0.1 + 0.2 * (epoch / max_epochs)
            mask_ratio = min(mask_ratio, 0.3)
        else:
            mask_ratio = self.base_mask_ratio
        
        if self.expression_weighted:
            # 表达量越低,被mask的概率越高 (模拟真实Dropout)
            # 归一化表达量到[0, 1]
            x_min = x.min(dim=1, keepdim=True)[0]
            x_max = x.max(dim=1, keepdim=True)[0]
            x_norm = (x - x_min) / (x_max - x_min + 1e-6)
            
            # mask_prob = base_ratio * (1 - normalized_expression)
            mask_prob = mask_ratio * (1 - x_norm)
        else:
            mask_prob = torch.full((B, N), mask_ratio, device=device)
        
        # 只对非零值应用mask
        non_zero_mask = (x > 0).float()
        mask_prob = mask_prob * non_zero_mask
        
        # 伯努利采样
        mask = torch.bernoulli(mask_prob)
        
        # 应用mask (设为0或特殊token)
        masked_x = x.clone()
        masked_x[mask.bool()] = 0.0
        
        return masked_x, x.clone(), mask


class SingleCellDataset(Dataset):
    """
    单细胞数据集
    
    支持:
    - H5AD格式读取
    - 高变基因筛选
    - 动态同源采样
    - 动态掩码
    """
    
    def __init__(
        self,
        data: np.ndarray,
        sampler: Optional[HomologousSampler] = None,
        masking: Optional[DynamicMasking] = None,
        gene_names: Optional[List[str]] = None
    ):
        """
        Args:
            data: 表达矩阵 [num_cells, num_genes] (Log1p标准化)
            sampler: 同源采样器
            masking: 动态掩码器
            gene_names: 基因名称列表
        """
        self.data = torch.from_numpy(data).float()
        self.sampler = sampler
        self.masking = masking
        self.gene_names = gene_names
        self.num_cells = data.shape[0]
        self.num_genes = data.shape[1]
        
        self.current_epoch = 0
        self.max_epochs = 100
    
    def set_epoch(self, epoch: int, max_epochs: int = 100):
        """设置当前epoch (用于课程学习)"""
        self.current_epoch = epoch
        self.max_epochs = max_epochs
    
    def __len__(self) -> int:
        return self.num_cells
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        获取一个样本
        
        如果使用同源采样,返回完整的[B, N]批次
        否则返回单个细胞[N]
        """
        if self.sampler is not None:
            # 获取完整批次 (锚点 + 邻居)
            batch_data = self.sampler.get_batch(idx)
            x = torch.from_numpy(batch_data).float()
        else:
            x = self.data[idx].unsqueeze(0)
        
        # 应用动态掩码
        if self.masking is not None:
            masked_x, target, mask = self.masking(
                x, 
                epoch=self.current_epoch,
                max_epochs=self.max_epochs
            )
            return {
                'input': masked_x,
                'target': target,
                'mask': mask,
                'index': idx
            }
        else:
            return {
                'input': x,
                'target': x,
                'mask': torch.zeros_like(x),
                'index': idx
            }


def create_dataloader(
    data: np.ndarray,
    batch_size: int = 64,
    k_neighbors: int = 63,
    mask_ratio: float = 0.15,
    cluster_labels: Optional[np.ndarray] = None,
    num_workers: int = 0,
    shuffle: bool = True
) -> DataLoader:
    """
    创建数据加载器的便捷函数
    
    Args:
        data: 表达矩阵 [num_cells, num_genes]
        batch_size: 批次大小 (应等于k_neighbors + 1)
        k_neighbors: 邻居数量
        mask_ratio: 掩码比例
        cluster_labels: 细胞簇标签
        num_workers: 数据加载工作进程数
        shuffle: 是否打乱
    
    Returns:
        DataLoader
    """
    # 创建同源采样器
    sampler = HomologousSampler(
        data=data,
        k=k_neighbors,
        cluster_labels=cluster_labels
    )
    
    # 创建动态掩码器
    masking = DynamicMasking(base_mask_ratio=mask_ratio)
    
    # 创建数据集
    dataset = SingleCellDataset(
        data=data,
        sampler=sampler,
        masking=masking
    )
    
    # 创建DataLoader
    # 注意: 由于每个样本已经是一个完整批次[B, N],
    # DataLoader的batch_size应该设为1
    loader = DataLoader(
        dataset,
        batch_size=1,  # 每个样本已经是批次
        sampler=sampler.get_sampler() if shuffle else None,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return loader


def preprocess_adata(
    adata,
    n_top_genes: int = 2048,
    target_sum: float = 1e4
):
    """
    预处理AnnData对象
    
    Args:
        adata: AnnData对象
        n_top_genes: 高变基因数量
        target_sum: 标准化目标总和
    
    Returns:
        data: 处理后的表达矩阵 [num_cells, num_genes]
        gene_names: 基因名称列表
    """
    if not SCANPY_AVAILABLE:
        raise ImportError("scanpy is required for preprocessing")
    
    import scanpy as sc
    
    # 标准化
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    
    # 高变基因筛选
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor='seurat_v3')
    adata = adata[:, adata.var['highly_variable']]
    
    # 提取数据
    data = adata.X
    if hasattr(data, 'toarray'):
        data = data.toarray()
    
    gene_names = adata.var_names.tolist()
    
    return data.astype(np.float32), gene_names
