import torch
from src.ijepa.data import get_cifar10_loaders


def test_batch():
    train_loader, test_loader = get_cifar10_loaders(batch_size=256, num_workers=0)

    x, y = next(iter(train_loader))
    assert x.shape == (256, 3, 32, 32), x.shape
    assert x.dtype == torch.float32
    assert y.shape == (256,) and y.dtype == torch.int64
    assert 0 <= y.min() and y.max() <= 9

    # Normalisation : moyenne ~ 0 et écart-type ~ 1 par canal (tolérance large, un seul batch)
    mean = x.mean(dim=(0, 2, 3))
    std = x.std(dim=(0, 2, 3))
    assert torch.all(mean.abs() < 0.15), mean
    assert torch.all((std - 1).abs() < 0.15), std

    assert len(train_loader.dataset) == 50_000
    assert len(test_loader.dataset) == 10_000


if __name__ == "__main__":
    test_batch()
    print("OK")