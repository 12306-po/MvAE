# utils.py
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import random
import pickle
from sklearn.preprocessing import MinMaxScaler

def set_seed(seed=42):
    """Fix all random seeds to ensure the reproducibility of the experiment"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_and_preprocess_multi_view(expr_path, en_path, annotation_path):
    """Load and preprocess multi-view data (gene expression + enhancer)"""
    # Read data
    expr_matrix = pd.read_csv(expr_path, index_col=0)
    en_matrix = pd.read_csv(en_path, index_col=0)
    annotations = pd.read_csv(annotation_path, index_col=0)

    # Transpose the data matrix (with samples as rows and features as columns)
    expr_matrix_t = expr_matrix.T
    en_matrix_t = en_matrix.T

    # Find common samples and align them
    common_samples = sorted(set(expr_matrix_t.index) & set(en_matrix_t.index) & set(annotations.index))
    expr_matrix_t = expr_matrix_t.loc[common_samples]
    en_matrix_t = en_matrix_t.loc[common_samples]
    annotations = annotations.loc[common_samples]

    # Min-Max normalization (0-1 interval)
    def scale_matrix(matrix):
        scaler = MinMaxScaler(feature_range=(0, 1))
        return scaler.fit_transform(matrix), scaler

    expr_data_scaled, scaler_expr = scale_matrix(expr_matrix_t.values)
    en_data_scaled, scaler_en = scale_matrix(en_matrix_t.values)

    # Convert to PyTorch tensor
    expr_data = torch.tensor(expr_data_scaled, dtype=torch.float32)
    en_data = torch.tensor(en_data_scaled, dtype=torch.float32)

    # Process cell type labels (encoded as numbers)
    label_encoder = {label: i for i, label in enumerate(annotations['celltype'].unique())}
    labels = torch.tensor(annotations['celltype'].map(label_encoder).values, dtype=torch.long)
    num_classes = len(label_encoder)

    # Return all processed data
    return expr_data, en_data, labels, num_classes, expr_matrix_t, en_matrix_t, scaler_expr, scaler_en, annotations

def load_and_preprocess_single_view(data_path, annotation_path):
    """Load and preprocess single-view data (gene expression only)"""
    data_matrix = pd.read_csv(data_path, index_col=0)
    annotations = pd.read_csv(annotation_path, index_col=0)
    
    # Transpose the data matrix
    data_matrix_t = data_matrix.T
    
    # Aligned samples
    common_samples = sorted(set(data_matrix_t.index) & set(annotations.index))
    data_matrix_t = data_matrix_t.loc[common_samples]
    annotations = annotations.loc[common_samples]
    
    # Normalization
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data_matrix_t)
    data = torch.tensor(data_scaled, dtype=torch.float32)
    
    # Process tags
    label_encoder = {label: i for i, label in enumerate(annotations['celltype'].unique())}
    labels = torch.tensor(annotations['celltype'].map(label_encoder).values, dtype=torch.long)
    num_classes = len(label_encoder)
    
    return data, labels, num_classes, data_matrix_t, scaler, annotations

def multi_view_loss_function(x1, x2, x1_recon, x2_recon, logits, labels, alpha, beta):
    """Multi-view model loss function (reconstruction loss + classification loss)"""
    recon_loss = nn.MSELoss()(x1_recon, x1) + nn.MSELoss()(x2_recon, x2)
    classification_loss = nn.CrossEntropyLoss()(logits, labels)
    return alpha * recon_loss + beta * classification_loss

def single_view_loss_function(x, x_recon, logits, labels, alpha, beta):
    """Loss function of single-view model"""
    recon_loss = nn.MSELoss()(x_recon, x)
    classification_loss = nn.CrossEntropyLoss()(logits, labels)
    return alpha * recon_loss + beta * classification_loss
