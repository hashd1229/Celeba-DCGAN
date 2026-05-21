import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from torchvision.utils import make_grid
from torch.amp import autocast, GradScaler

from models.generator import Generator
from models.discriminator import Discriminator
from utils.dataset import get_dataloader
from utils.save_utils import save_checkpoint, save_generated_images
from utils.seed import set_seed

import config


if __name__ == '__main__':
    set_seed()

    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.SAMPLE_DIR, exist_ok=True)

    print(f"Using device: {config.DEVICE}")

    loader = get_dataloader(
        config.DATASET_PATH,
        config.IMAGE_SIZE,
        config.BATCH_SIZE,
        config.NUM_WORKERS,
    )

    netG = Generator(
        config.Z_DIM,
        config.CHANNELS_IMG,
        config.FEATURES_GEN,
    ).to(config.DEVICE)


    netD = Discriminator(
        config.CHANNELS_IMG,
        config.FEATURES_DISC,
    ).to(config.DEVICE)


    criterion = nn.BCEWithLogitsLoss()

    optG = optim.Adam(
        netG.parameters(),
        lr=config.LEARNING_RATE,
        betas=(config.BETA1, 0.999),
    )

    optD = optim.Adam(
        netD.parameters(),
        lr=config.LEARNING_RATE,
        betas=(config.BETA1, 0.999),
    )

    fixed_noise = torch.randn(64, config.Z_DIM, 1, 1).to(config.DEVICE)

    scaler_g = GradScaler('cuda')
    scaler_d = GradScaler('cuda')

    step = 0


    for epoch in range(config.NUM_EPOCHS):
        loop = tqdm(loader, leave=True)

        for batch_idx, (real, _) in enumerate(loop):
            real = real.to(config.DEVICE)

            noise = torch.randn(
                real.shape[0],
                config.Z_DIM,
                1,
                1,
            ).to(config.DEVICE)

            with autocast('cuda'):
                fake = netG(noise)

                disc_real = netD(real).reshape(-1)
                lossD_real = criterion(
                    disc_real,
                    torch.ones_like(disc_real) * 0.9,
                )

                disc_fake = netD(fake.detach()).reshape(-1)
                lossD_fake = criterion(
                    disc_fake,
                    torch.zeros_like(disc_fake),
                )

                lossD = (lossD_real + lossD_fake) / 2

            optD.zero_grad()
            scaler_d.scale(lossD).backward()
            scaler_d.step(optD)
            scaler_d.update()

            with autocast('cuda'):
                output = netD(fake).reshape(-1)
                lossG = criterion(output, torch.ones_like(output) * 0.9)

            optG.zero_grad()
            scaler_g.scale(lossG).backward()
            scaler_g.step(optG)
            scaler_g.update()

            loop.set_description(f"Epoch [{epoch}/{config.NUM_EPOCHS}]")
            loop.set_postfix(
                lossD=lossD.item(),
                lossG=lossG.item(),
            )

            step += 1

        with torch.no_grad():
            fake = netG(fixed_noise)
            save_generated_images(fake, epoch, config.SAMPLE_DIR)

        save_checkpoint(
            netG,
            optG,
            f"{config.CHECKPOINT_DIR}/generator_epoch_{epoch}.pth",
        )

        save_checkpoint(
            netD,
            optD,
            f"{config.CHECKPOINT_DIR}/discriminator_epoch_{epoch}.pth",
        )

    print("Training Finished")
