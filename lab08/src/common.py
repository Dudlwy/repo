"""Shared utilities for Lab 8: reproducibility seeds, Fashion-MNIST loading, and timing."""

from pathlib import Path
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


REPO_ROOT = Path(__file__).resolve().parents[2]
LAB_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = LAB_DIR / "results"


def set_seeds(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_fashion_mnist_loaders(batch_size: int = 128, data_dir: Path = DATA_DIR):
    """Download if missing and return Fashion-MNIST train and test DataLoaders."""
    data_dir.mkdir(parents=True, exist_ok=True)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_dataset = datasets.FashionMNIST(
        root=str(data_dir), train=True, download=True, transform=transform
    )
    test_dataset = datasets.FashionMNIST(
        root=str(data_dir), train=False, download=True, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_dataset, test_dataset, train_loader, test_loader


class FashionCNN(nn.Module):
    """Compact CNN baseline for Fashion-MNIST (28x28 grayscale, 10 classes)."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        return self.fc2(x)


def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Compute classification accuracy on a DataLoader."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0


def benchmark_single_sample_latency_ms(
    predict_fn, sample: torch.Tensor, repeats: int = 100
) -> float:
    """Warm up once, repeat single-sample inference `repeats` times, return median ms."""
    _ = predict_fn(sample)
    times_ms = []
    for _ in range(repeats):
        start = time.perf_counter()
        _ = predict_fn(sample)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        times_ms.append(elapsed_ms)
    return float(np.median(times_ms))


def get_file_size_kb(path: Path) -> float:
    """Return file size in kilobytes (1024 bytes)."""
    return path.stat().st_size / 1024.0 if path.exists() else 0.0