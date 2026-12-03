import os
import argparse
import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset

from utils import set_seed, load_and_preprocess_multi_view
from model import ImprovedMultiViewAutoencoder
from train import train_model_self_attention


def parse_args():
    parser = argparse.ArgumentParser(description="MvAE Multi-view Autoencoder")
    parser.add_argument("--expr_path", type=str, required=True, help="Gene expression CSV path")
    parser.add_argument("--en_path", type=str, required=True, help="Enhancer activity CSV path")
    parser.add_argument("--annotation_path", type=str, required=True, help="Annotation CSV path")
    parser.add_argument("--dataset_name", type=str, required=True, help="Dataset name")
    return parser.parse_args()


def build_dataloader(expr_data, en_data, labels, batch_size=32, seed=42):
    dataset = TensorDataset(expr_data, en_data, labels)
    g = torch.Generator().manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        num_workers=0
    )
    return dataloader


def save_reconstruction_csv(array, index, columns, path):
    df = pd.DataFrame(array, index=index, columns=columns)
    df.to_csv(path)
    return df


def main():
    args = parse_args()
    os.makedirs("outputs", exist_ok=True)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Training with fixed parameters: alpha=0.6, beta=1.85")

    expr_data, en_data, labels, num_classes, expr_matrix_t, en_matrix_t, scaler_expr, scaler_en, annotations = \
        load_and_preprocess_multi_view(
            args.expr_path,
            args.en_path,
            args.annotation_path
        )

    expr_data = expr_data.to(device)
    en_data = en_data.to(device)
    labels = labels.to(device)

    input_dim1 = expr_data.shape[1]
    input_dim2 = en_data.shape[1]
    hidden_dims = [1024, 512, 256]
    latent_dim1 = 128
    latent_dim2 = 128
    fusion_dim = 128
    num_epochs = 20
    learning_rate = 0.0001
    batch_size = 32

    dataloader = build_dataloader(
        expr_data,
        en_data,
        labels,
        batch_size=batch_size,
        seed=42
    )

    print(f"\n===== Training Attention Model with alpha=0.6, beta=1.85 =====")

    set_seed(42)
    attention_model = ImprovedMultiViewAutoencoder(
        input_dim1,
        input_dim2,
        hidden_dims,
        latent_dim1,
        latent_dim2,
        fusion_dim,
        num_classes
    ).to(device)

    train_model_self_attention(
    attention_model,
    dataloader,
    num_epochs=num_epochs,
    learning_rate=learning_rate,
    alpha=0.6,
    beta=1.85,
    device=device,
    seed=42
)

    attention_model.eval()
    with torch.no_grad():
        x1_recon_attention, _, _, _, _, _ = attention_model(expr_data, en_data)
        rec_attention_expr = x1_recon_attention.cpu().numpy()

    attention_recon_path = os.path.join(
        "outputs",
        f"{args.dataset_name}_final_attention_recon.csv"
    )

    X_attention_recon = save_reconstruction_csv(
        rec_attention_expr,
        index=expr_matrix_t.index,
        columns=expr_matrix_t.columns,
        path=attention_recon_path
    )

    print(f"\nReconstruction matrix saved to: {attention_recon_path}")
    

if __name__ == "__main__":
    main()
