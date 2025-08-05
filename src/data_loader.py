import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Import dummy data generator
from generate_dummy_data import create_dummy_dataset

def get_dataloaders(train_path, test_path, batch_size=32):
    # Auto-generate dummy data if folders missing
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print("Data folder not found. Generating dummy data...")
        create_dummy_dataset()

    transform = transforms.Compose([
        transforms.Grayscale(),       # Convert to grayscale
        transforms.Resize((64, 64)),  # Resize to 64x64
        transforms.ToTensor(),        # Convert to tensor
    ])

    # Load datasets
    train_dataset = datasets.ImageFolder(train_path, transform=transform)
    test_dataset = datasets.ImageFolder(test_path, transform=transform)

    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
