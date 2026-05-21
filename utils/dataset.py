import os
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


class ImageDataset(Dataset):
    """Custom dataset for loading images from a directory without class structure."""
    
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        
        # Get all image files from the directory
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
        for filename in os.listdir(root_dir):
            if os.path.splitext(filename)[1].lower() in valid_extensions:
                self.image_paths.append(os.path.join(root_dir, filename))
        
        if len(self.image_paths) == 0:
            raise FileNotFoundError(f"No images found in {root_dir}")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, 0  # Return tuple: (image, dummy_label)


def get_dataloader(path, image_size, batch_size, workers):
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.5 for _ in range(3)],
            [0.5 for _ in range(3)],
        ),
    ])

    dataset = ImageDataset(
        root_dir=path,
        transform=transform,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=True,
    )

    return loader