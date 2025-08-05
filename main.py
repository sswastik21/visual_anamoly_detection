import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from src.data_loader import get_dataloaders
from src.model import Autoencoder
from generate_dummy_data import create_dummy_dataset

# ---------- 1. TRAINING FUNCTION ----------
def train_model(model, train_loader, criterion, optimizer, epochs=10, device="cpu"):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for images, _ in train_loader:
            images = images.to(device)
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, images)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")


# ---------- 2. EVALUATION + RECONSTRUCTION VISUALIZATION ----------
def evaluate_and_visualize(model, test_loader, device="cpu"):
    model.eval()
    images, labels = next(iter(test_loader))  # One batch
    images = images.to(device)
    with torch.no_grad():
        outputs = model(images)

    # Show first 5 reconstructions
    fig, axs = plt.subplots(2, 5, figsize=(10, 4))
    for i in range(5):
        axs[0, i].imshow(images[i][0].cpu(), cmap='gray')
        axs[0, i].set_title("Original")
        axs[0, i].axis('off')

        axs[1, i].imshow(outputs[i][0].cpu(), cmap='gray')
        axs[1, i].set_title("Reconstruction")
        axs[1, i].axis('off')

    plt.tight_layout()
    plt.show()


# ---------- 3. ANOMALY DETECTION ----------
def compute_reconstruction_errors(model, test_loader, device="cpu"):
    model.eval()
    errors = []
    labels_list = []

    criterion = nn.MSELoss(reduction='mean')
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            loss = criterion(outputs, images)
            errors.append(loss.item())
            labels_list.extend(labels.numpy())

    return errors, labels_list


# ---------- 4. MAIN ----------
if __name__ == "__main__":
    # DEVICE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Step 1: Create dummy dataset
    create_dummy_dataset()

    # Step 2: Load data
    train_loader, test_loader = get_dataloaders("data/train", "data/test")

    # Step 3: Initialize model, loss, optimizer
    model = Autoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Step 4: Train
    train_model(model, train_loader, criterion, optimizer, epochs=10, device=device)

    # Step 5: Visualize reconstruction
    evaluate_and_visualize(model, test_loader, device=device)

    # Step 6: Compute reconstruction errors (anomaly scores)
    errors, labels = compute_reconstruction_errors(model, test_loader, device=device)

    # Step 7: Plot bar chart
    plt.bar(range(len(errors)), errors, color='blue')
    plt.xlabel("Sample Index")
    plt.ylabel("Reconstruction Error")
    plt.title("Anomaly Scores (Higher = More Anomalous)")
    plt.show()
