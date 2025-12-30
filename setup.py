"""
Nano-Evoformer 安装脚本
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="nano-evoformer",
    version="0.1.0",
    author="Nano-Evoformer Team",
    description="单细胞演化结构网络 - 基于AlphaFold 2的轻量化单细胞分析模型",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-repo/nano-evoformer",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Bio-Informatics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
        "tqdm>=4.62.0",
    ],
    extras_require={
        "full": [
            "scanpy>=1.9.0",
            "anndata>=0.8.0",
            "pandas>=1.3.0",
            "h5py>=3.0.0",
            "faiss-gpu>=1.7.0",
            "matplotlib>=3.5.0",
            "seaborn>=0.11.0",
            "networkx>=2.6.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "jupyter>=1.0.0",
            "tensorboard>=2.8.0",
        ],
    },
)
