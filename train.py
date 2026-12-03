# train.py
import torch
import torch.optim as optim
import pickle
from utils import set_seed, multi_view_loss_function, single_view_loss_function

def train_model_self_attention(model, dataloader, num_epochs, learning_rate, alpha, beta, device, seed=42):
    """Train a multi-view autoencoder model"""
    set_seed(seed)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_history = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        
        for batch in dataloader:
            x1_batch, x2_batch, labels_batch = batch
            # Move batch data to target device
            x1_batch = x1_batch.to(device)
            x2_batch = x2_batch.to(device)
            labels_batch = labels_batch.to(device)
            
            # Gradient zeroing
            optimizer.zero_grad()
            
            # Forward propagation
            x1_recon, x2_recon, logits, _, _, _ = model(x1_batch, x2_batch)
            
            # Calculate the loss
            loss = multi_view_loss_function(x1_batch, x2_batch, x1_recon, x2_recon, logits, labels_batch, alpha, beta)
            
            # Backpropagation + parameter update
            loss.backward()
            optimizer.step()
            
            # Cumulative loss
            total_loss += loss.item()
        
        # Calculate the average loss and record it
        avg_loss = total_loss / len(dataloader)
        loss_history.append(avg_loss)
        print(f"Epoch [{epoch + 1}/{num_epochs}], Average Loss: {avg_loss:.4f}")
    
    # Save the loss history
    with open('multi_view_loss_history.pkl', 'wb') as f:
        pickle.dump(loss_history, f)

def train_single_view_model(model, dataloader, num_epochs, learning_rate, alpha, beta, model_name, device, seed=42):
    """Training a single-view model (ablation experiment)"""
    set_seed(seed)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_history = []
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        
        for batch in dataloader:
            x_batch, labels_batch = batch
            # Move batch data to target device
            x_batch = x_batch.to(device)
            labels_batch = labels_batch.to(device)
            
            optimizer.zero_grad()
            x_recon, logits, _, _ = model(x_batch)
            loss = single_view_loss_function(x_batch, x_recon, logits, labels_batch, alpha, beta)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        loss_history.append(avg_loss)
        print(f"{model_name} - Epoch [{epoch + 1}/{num_epochs}], Average Loss: {avg_loss:.4f}")
    
    # Save the loss history and model parameters
    with open(f'{model_name}_loss_history.pkl', 'wb') as f:
        pickle.dump(loss_history, f)
    torch.save(model.state_dict(), f'{model_name}_parameters.pth')
