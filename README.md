
# MvAE
## 1. Introduction

-We introduce GLNE as an explicit second modality for scRNA-seq representation learning, bridging energy landscape theory with deep generative models.

-We propose a biologically interpretable multi-view autoencoder that jointly models static gene expression and dynamic regulatory activity.

-MvAE demonstrate that integrating energy-based features consistently improves clustering, trajectory inference, and intermediate-state discovery across diverse biological systems


<p align="center">
  <img  src="https://github.com/user-attachments/assets/af812926-7fb2-4cb8-a827-e76ddb5e6e4f" />

</p>




</div>

## 2. Installation

- Recommended: An NVIDIA GPU with CUDA support for GPU acceleration

### 2.1 clone 
```
git clone https://github.com/threewater-dot/MvAE.git
``` 
### 2.2 Create the environment and install dependencies
```
cd MvAE
conda create -y --name MvAE_env
conda activate MvAE_env
conda install --yes --file requirements.txt

```

### 2.3 Install torch
```
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 -c pytorch
```

### 2.4 Install torch (CPU only)
```
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 cpuonly -c pytorch
```

## Usage

### Inferring multi-view reconstruction and cell type classification from scRNA-seq data

### Command line usage

```
python main.py --expr_path ./data/gene-counts.csv --en_path ./data/en-counts.csv --annotation_path ./data/Barcode.csv  --dataset_name  romanov
```

--expr_path  

  Path of gene expression matrix (CSV format)

--en_path   

  Enhancer activity matrix path (CSV format)

--annotation_path            
  
  Path of the cell type annotation file (CSV format)
