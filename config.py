import torch

IMAGE_SIZE = 64
BATCH_SIZE = 64
CHANNELS_IMG = 3
Z_DIM = 100
NUM_EPOCHS = 50
FEATURES_DISC = 64
FEATURES_GEN = 64
LEARNING_RATE = 1e-4
BETA1 = 0.5
NUM_WORKERS = 2

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATASET_PATH = "data/celeba/img_align_celeba"

CHECKPOINT_DIR = "outputs/checkpoints"
SAMPLE_DIR = "outputs/samples"