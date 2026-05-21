import os
import torch
from torchvision.utils import save_image


def save_checkpoint(model, optimizer, filename):
    checkpoint = {
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }

    torch.save(checkpoint, filename)


@torch.no_grad()
def save_generated_images(fake_images, epoch, folder):
    os.makedirs(folder, exist_ok=True)

    # Denormalize from [-1, 1] to [0, 1] range
    fake_images = (fake_images + 1) / 2
    fake_images = torch.clamp(fake_images, 0, 1)

    save_image(
        fake_images,
        f"{folder}/epoch_{epoch}.png",
        normalize=False,
    )