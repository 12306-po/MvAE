# model.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class FeatureLevelAttention(nn.Module):
    """Feature-level self-attention mechanism (preprocessing input features)"""
    def __init__(self, input_dim):
        super(FeatureLevelAttention, self).__init__()
        self.query = nn.Linear(input_dim, input_dim)
        self.key = nn.Linear(input_dim, input_dim)
        self.value = nn.Linear(input_dim, input_dim)
        self.softmax = nn.Softmax(dim=-1)
    
    def forward(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scale = math.sqrt(x.size(-1))
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        attention_weights = self.softmax(attention_scores)
        attended_features = torch.matmul(attention_weights, V)
        
        return attended_features

class HierarchicalAttention(nn.Module):
    """Hierarchical attention mechanism (feature-level + view-level)"""
    def __init__(self, input_dim1, input_dim2, latent_dim):
        super(HierarchicalAttention, self).__init__()
        self.feature_attention1 = FeatureLevelAttention(input_dim1)
        self.feature_attention2 = FeatureLevelAttention(input_dim2)
        self.view_attention = nn.Linear(latent_dim * 2, 2)
    
    def forward(self, x1, x2, z1, z2):
        # Feature-level attention
        x1_att = self.feature_attention1(x1)
        x2_att = self.feature_attention2(x2)
        
        # View-level attention
        z_concat = torch.cat((z1, z2), dim=1)
        view_weights = F.softmax(self.view_attention(z_concat), dim=1)
        z3 = view_weights[:, 0].unsqueeze(1) * z1 + view_weights[:, 1].unsqueeze(1) * z2
        
        return z3, x1_att, x2_att

def create_encoder(input_dim, hidden_dims, latent_dim, dropout_rate=0.2):
    """Create an encoder structure (fully connected layer + ReLU)"""
    layers = []
    dims = [input_dim] + hidden_dims
    for i in range(len(dims) - 1):
        layers.extend([
            nn.Linear(dims[i], dims[i + 1]),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        ])
    layers.append(nn.Linear(hidden_dims[-1], latent_dim))
    return nn.Sequential(*layers)

def create_decoder(fusion_dim, hidden_dims, output_dim):
    """Create a decoder structure (fully connected layer + ReLU)"""
    layers = []
    dims = [fusion_dim] + hidden_dims[::-1]
    for i in range(len(dims) - 1):
        layers.extend([
            nn.Linear(dims[i], dims[i + 1]),
            nn.ReLU()
        ])
    layers.append(nn.Linear(hidden_dims[0], output_dim))
    return nn.Sequential(*layers)

class ImprovedMultiViewAutoencoder(nn.Module):
    """Improved Multi-View Autoencoder (with Hierarchical Attention Mechanism)"""
    def __init__(self, input_dim1, input_dim2, hidden_dims, latent_dim1, latent_dim2, fusion_dim, num_classes):
        super(ImprovedMultiViewAutoencoder, self).__init__()
        self.num_classes = num_classes
        
        # encoder
        self.encoder1 = create_encoder(input_dim1, hidden_dims, latent_dim1)
        self.encoder2 = create_encoder(input_dim2, hidden_dims, latent_dim2)
        
        # Hierarchical Attention
        self.hierarchical_attention = HierarchicalAttention(input_dim1, input_dim2, latent_dim1)
        
        # decoder
        self.decoder1 = create_decoder(fusion_dim, hidden_dims, input_dim1)
        self.decoder2 = create_decoder(fusion_dim, hidden_dims, input_dim2)
        
        # Classification header
        self.classifier = nn.Linear(fusion_dim, num_classes)
    
    def forward(self, x1, x2):
        # coding
        z1 = self.encoder1(x1)
        z2 = self.encoder2(x2)
        
        # Hierarchical Attention Fusion
        z3, x1_att, x2_att = self.hierarchical_attention(x1, x2, z1, z2)
        
        # Decode
        x1_recon = self.decoder1(z3)
        x2_recon = self.decoder2(z3)
        
        # Classification prediction
        logits = self.classifier(z3)
        
        return x1_recon, x2_recon, logits, z3, x1_att, x2_att

class SingleViewAutoencoder(nn.Module):
    """Single-view autoencoder (for ablation experiments)"""
    def __init__(self, input_dim, hidden_dims, latent_dim, num_classes):
        super(SingleViewAutoencoder, self).__init__()
        self.num_classes = num_classes
        self.encoder = create_encoder(input_dim, hidden_dims, latent_dim)
        self.feature_attention = FeatureLevelAttention(input_dim)
        self.decoder = create_decoder(latent_dim, hidden_dims, input_dim)
        self.classifier = nn.Linear(latent_dim, num_classes)
    
    def forward(self, x):
        x_att = self.feature_attention(x)
        z = self.encoder(x)
        x_recon = self.decoder(z)
        logits = self.classifier(z)
        return x_recon, logits, z, x_att
