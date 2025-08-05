import torch
import torch.nn as nn
import torch.optim as optim
from src.model import Autoencoder

def train_autoencoder(train_loader, epochs=20, lr=1e-3, device='cpu'):
    model = Autoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        running_loss = 0
        for imgs, _ in train_loader:
            imgs = imgs.to(device)

            # Forward pass
            outputs = model(imgs)
            loss = criterion(outputs, imgs)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")

    return model
