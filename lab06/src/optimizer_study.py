import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import DataLoader
from model_utils import CNN, get_datasets, evaluate, set_seed, RESULTS_DIR

def run_experiment(opt_name, sched_name, train_loader, val_loader, test_loader):
    set_seed(42)
    model = CNN()
    criterion = nn.CrossEntropyLoss()

    if opt_name == "SGD":
        optimizer = optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    else:
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

    if sched_name == "StepLR":
        scheduler = StepLR(optimizer, step_size=3, gamma=0.5)
    elif sched_name == "CosineAnnealingLR":
        scheduler = CosineAnnealingLR(optimizer, T_max=10)
    elif sched_name == "ReduceLROnPlateau":
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    else:
        scheduler = None

    for epoch in range(10):
        model.train()
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()

        # Validation loss for ReduceLROnPlateau
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_b, y_b in val_loader:
                val_loss += criterion(model(X_b), y_b).item()
        val_loss /= len(val_loader)

        if sched_name == "ReduceLROnPlateau":
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

    final_acc = evaluate(model, test_loader)
    return round(final_acc, 2)

def main():
    train_dataset, val_dataset, test_dataset = get_datasets()
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    configs = [
        ("Adam", "None"),
        ("Adam", "StepLR"),
        ("Adam", "CosineAnnealingLR"),
        ("Adam", "ReduceLROnPlateau"),
        ("SGD", "None"),
        ("SGD", "CosineAnnealingLR"),
    ]

    results = []
    for opt_name, sched_name in configs:
        acc = run_experiment(opt_name, sched_name, train_loader, val_loader, test_loader)
        print(f"Optimizer: {opt_name:4s} | Scheduler: {sched_name:18s} | 10-Epoch Test Acc: {acc:.2f}%")
        results.append({"optimizer": opt_name, "scheduler": sched_name, "test_acc_pct": acc})

    pd.DataFrame(results).to_csv(os.path.join(RESULTS_DIR, "optimizer_scheduler_study.csv"), index=False)

if __name__ == "__main__":
    main()