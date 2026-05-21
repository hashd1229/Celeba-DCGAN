Output Images = https://drive.google.com/drive/folders/1q6z04RWP9Jp0jNdkp-H7bCR830yYQoR9?usp=sharing

# DCGAN: Deep Convolutional Generative Adversarial Network for Face Generation

A PyTorch implementation of a Deep Convolutional Generative Adversarial Network (DCGAN) trained on the CelebA dataset to generate realistic human faces.


## 🎯 Overview

This project implements a DCGAN architecture that learns to generate synthetic human faces using the CelebA dataset. The model consists of two neural networks:
- **Generator**: Creates realistic images from random noise
- **Discriminator**: Distinguishes between real and generated images

The two networks are trained adversarially, where the generator tries to fool the discriminator while the discriminator tries to correctly classify images.

## ✨ Features

- **DCGAN Architecture**: Follows the original DCGAN paper with convolutional transpose layers
- **Mixed Precision Training**: Uses PyTorch's AMP (Automatic Mixed Precision) for faster training
- **CelebA Dataset Support**: Loads and preprocesses face images from the CelebA dataset
- **Checkpoint Management**: Saves model weights for later inference
- **Image Generation**: Generate high-quality face images from trained models
- **Reproducible**: Fixed random seeds for consistent results

## 📁 Project Structure

```
GAN/
├── config.py                          # Configuration parameters
├── train.py                           # Training script
├── generate.py                        # Image generation script
├── requirements.txt                   # Python dependencies
├── models/
│   ├── generator.py                   # Generator network
│   └── discriminator.py               # Discriminator network
├── utils/
│   ├── dataset.py                     # CelebA dataset loader
│   ├── save_utils.py                  # Checkpoint and image saving utilities
│   └── seed.py                        # Random seed management
├── data/
│   └── celeba/
│       └── img_align_celeba/          # CelebA image dataset
├── outputs/
│   ├── checkpoints/                   # Saved model weights
│   └── samples/                       # Generated image samples
└── README.md                          # This file
```

### Training

Start training the model:

```bash
python train.py
```

The training script will:
1. Load the CelebA dataset from the configured path
2. Initialize the Generator and Discriminator networks
3. Train for `NUM_EPOCHS` iterations
4. Save checkpoints periodically
5. Generate sample images every epoch for monitoring progress

**Expected output:**
- Model checkpoints saved to `outputs/checkpoints/`
- Generated sample images saved to `outputs/samples/`
- Training progress displayed with loss values

### Generating Images

Generate new face images using a trained model:

```bash
python generate.py
```

The script will:
1. Load the pre-trained generator weights
2. Generate 64 random face images
3. Save the results to `generated_faces.png`

**Note:** Update the checkpoint path in `generate.py` if using different epoch weights.

## 🧠 Model Architecture

### Generator
- **Input**: 100-dimensional random noise vector
- **Architecture**: 
  - Transpose Convolution layers with increasing resolution
  - Batch Normalization for training stability
  - ReLU activations for intermediate layers
  - Tanh activation for final output (range: [-1, 1])
- **Output**: 64×64 RGB images

### Discriminator
- **Input**: 64×64 RGB images
- **Architecture**:
  - Convolutional layers with increasing feature depth
  - Batch Normalization (except first layer)
  - LeakyReLU activations (0.2 slope)
  - Fully connected output for binary classification
- **Output**: Single value for real/fake classification

Both networks use:
- **Weight Initialization**: Normal distribution (mean=0, std=0.02) per DCGAN paper
- **Batch Normalization**: For stable training
- **Optimization**: Adam optimizer with learning rate 1e-4 and β₁=0.5

## 📦 Requirements

- Python 3.8+
- PyTorch ≥ 2.0.0
- torchvision ≥ 0.15.0
- torchaudio ≥ 2.0.0
- NumPy ≥ 1.21.0
- Matplotlib ≥ 3.5.0
- Pillow ≥ 8.0.0
- tqdm ≥ 4.50.0

Install all dependencies:
```bash
pip install -r requirements.txt
```

## 📊 Results

After training for 50 epochs on CelebA:
- Generated images become increasingly realistic
- Model learns facial features: eyes, nose, mouth, hair
- Sample images saved at regular intervals to monitor training progress
- Model checkpoints enable resuming training or generating new images

