import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")
os.makedirs(RESULTS_DIR, exist_ok=True)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.net(x)

def get_datasets():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])
    full_train = datasets.FashionMNIST(root=DATA_DIR, train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST(root=DATA_DIR, train=False, download=True, transform=transform)
    train_dataset, val_dataset = random_split(
        full_train, [55000, 5000], generator=torch.Generator().manual_seed(42)
    )
    return train_dataset, val_dataset, test_dataset

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X_b, y_b in loader:
            preds = torch.argmax(model(X_b), dim=1)
            correct += (preds == y_b).sum().item()
            total += y_b.size(0)
    return (correct / total) * 100