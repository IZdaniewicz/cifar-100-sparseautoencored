from __future__ import annotations

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def create_cifar100_loaders(batch_size: int = 128, num_workers: int = 4, data_root: str = "./data"):
    """Create CIFAR-100 loaders resized and normalized for ImageNet-pretrained ResNet."""
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    train_dataset = datasets.CIFAR100(root=data_root, train=True, download=False, transform=transform)
    test_dataset = datasets.CIFAR100(root=data_root, train=False, download=False, transform=transform)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader, train_dataset, test_dataset
