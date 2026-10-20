import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Statistiques usuelles de CIFAR-10 (train), calculées par canal RGB
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def get_cifar10_loaders(batch_size=128, num_workers=0, data_dir="data", pin_memory=None):
    """Renvoie (train_loader, test_loader). Les labels sont conservés."""
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    tf = transforms.Compose([
        transforms.ToTensor(),                          # uint8 [0,255] -> float [0,1], HWC -> CHW
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])

    train_set = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=tf)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=tf)

    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **common)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **common)
    return train_loader, test_loader