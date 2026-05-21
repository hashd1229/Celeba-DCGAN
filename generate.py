import torch
from torchvision.utils import save_image

from models.generator import Generator
import config


model = Generator(
    config.Z_DIM,
    config.CHANNELS_IMG,
    config.FEATURES_GEN,
).to(config.DEVICE)

checkpoint = torch.load(
    "outputs/checkpoints/generator_epoch_49.pth",
    map_location=config.DEVICE,
)

model.load_state_dict(checkpoint["state_dict"])
model.eval()

noise = torch.randn(64, config.Z_DIM, 1, 1).to(config.DEVICE)

with torch.no_grad():
    fake_images = model(noise)

save_image(
    fake_images,
    "generated_faces.png",
    normalize=True,
)

print("Generated images saved")