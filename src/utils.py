import matplotlib.pyplot as plt
import torch

def show_reconstruction(model, data_loader, device='cpu', num_images=5):
    model.eval()
    images_shown = 0
    fig, axes = plt.subplots(num_images, 2, figsize=(6, num_images*2))

    with torch.no_grad():
        for imgs, _ in data_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)

            for i in range(num_images):
                if images_shown >= num_images:
                    break
                # Original
                axes[i, 0].imshow(imgs[i].cpu().squeeze(), cmap='gray')
                axes[i, 0].set_title("Original")
                axes[i, 0].axis("off")

                # Reconstruction
                axes[i, 1].imshow(outputs[i].cpu().squeeze(), cmap='gray')
                axes[i, 1].set_title("Reconstruction")
                axes[i, 1].axis("off")

                images_shown += 1
            break

    plt.tight_layout()
    plt.show()
