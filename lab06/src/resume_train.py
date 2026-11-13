import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model_utils import CNN, get_datasets, evaluate, set_seed, RESULTS_DIR

def main():
    set_seed(42)
    train_dataset, _, test_dataset = get_datasets()
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    ckpt_path = os.path.join(RESULTS_DIR, "interrupt_epoch3.pth")
    criterion = nn.CrossEntropyLoss()

    # Phase 1: Train epochs 1..3 and interrupt
    model = CNN()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    print("=== Phase 1: Training up to Epoch 3 ===")
    for epoch in range(3):
        model.train()
        running_loss = 0.0
        for X_b, y_b in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}/5 | Loss: {running_loss/len(train_loader):.4f} | Test Acc: {evaluate(model, test_loader):.2f}%")

    torch.save({
        "epoch": 3,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict()
    }, ckpt_path)
    print(f"--> Interrupted and saved checkpoint to {ckpt_path}\n")

    # Phase 2: Fresh model/optimizer instances loaded from checkpoint
    resumed_model = CNN()
    resumed_optimizer = optim.Adam(resumed_model.parameters(), lr=1e-3)

    checkpoint = torch.load(ckpt_path)
    resumed_model.load_state_dict(checkpoint["model_state_dict"])
    resumed_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"]

    print(f"=== Phase 2: Resuming from Epoch {start_epoch + 1} ===")
    for epoch in range(start_epoch, 5):
        resumed_model.train()
        running_loss = 0.0
        for X_b, y_b in train_loader:
            resumed_optimizer.zero_grad()
            loss = criterion(resumed_model(X_b), y_b)
            loss.backward()
            resumed_optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}/5 | Loss: {running_loss/len(train_loader):.4f} | Test Acc: {evaluate(resumed_model, test_loader):.2f}%")

if __name__ == "__main__":
    main()