import os
import numpy as np
from PIL import Image

def create_dummy_dataset():
    # Paths
    train_path = "data/train/normal"
    test_normal_path = "data/test/normal"
    test_anomaly_path = "data/test/anomaly"

    # Create directories
    os.makedirs(train_path, exist_ok=True)
    os.makedirs(test_normal_path, exist_ok=True)
    os.makedirs(test_anomaly_path, exist_ok=True)

    # Generate 5 normal training images
    for i in range(5):
        arr = np.random.randint(100, 156, (64, 64), dtype=np.uint8)
        Image.fromarray(arr).save(os.path.join(train_path, f"img_{i}.png"))

    # Generate 3 normal test images
    for i in range(3):
        arr = np.random.randint(100, 156, (64, 64), dtype=np.uint8)
        Image.fromarray(arr).save(os.path.join(test_normal_path, f"img_{i}.png"))

    # Generate 2 anomaly test images (bright defect)
    for i in range(2):
        arr = np.random.randint(100, 156, (64, 64), dtype=np.uint8)
        arr[20:30, 20:30] = 255  # defect
        Image.fromarray(arr).save(os.path.join(test_anomaly_path, f"img_{i}.png"))

    print("Dummy dataset created at data/")

if __name__ == "__main__":
    create_dummy_dataset()
