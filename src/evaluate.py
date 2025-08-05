import torch
import numpy as np
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import os

def evaluate(model, test_loader, threshold=0.05, device='cpu'):
    model.eval()
    reconstruction_errors = []
    labels = []

    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            errors = torch.mean((imgs - outputs) ** 2, dim=[1,2,3]).cpu().numpy()
            reconstruction_errors.extend(errors)
            labels.extend(lbls.numpy())  # 0 = normal, 1 = anomaly

    scores = np.array(reconstruction_errors)
    roc_auc = roc_auc_score(labels, scores)
    print(f"ROC-AUC: {roc_auc:.4f}")

    # Save reconstruction error plot
    if not os.path.exists("results"):
        os.makedirs("results")
    plt.figure()
    plt.hist(scores[0:len(scores)//2], bins=50, alpha=0.5, label="Normal")
    plt.hist(scores[len(scores)//2:], bins=50, alpha=0.5, label="Anomaly")
    plt.legend()
    plt.title("Reconstruction Error Distribution")
    plt.savefig("results/reconstruction_error.png")

    return scores
