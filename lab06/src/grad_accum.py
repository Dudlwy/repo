import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model_utils import CNN, get_datasets, evaluate, set_seed

def train_mode(batch_size, accum_steps, train_dataset, test_loader):
    set_seed(42)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    model = CNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    losses = []
    for epoch in range(5):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        for i, (X_b, y_b) in enumerate(loader):
            loss = criterion(model(X_b), y_b) / accum_steps
            loss.backward()
            running_loss += loss.item() * accum_steps

            if (i + 1) % accum_steps == 0 or (i + 1) == len(loader):
                optimizer.step()
                optimizer.zero_grad()

        losses.append(round(running_loss / len(loader), 4))

    acc = evaluate(model, test_loader)
    return losses, round(acc, 2)

def main():
    train_dataset, _, test_dataset = get_datasets()
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    losses_256, acc_256 = train_mode(batch_size=256, accum_steps=1, train_dataset=train_dataset, test_loader=test_loader)
    losses_accum, acc_accum = train_mode(batch_size=64, accum_steps=4, train_dataset=train_dataset, test_loader=test_loader)

    print("=== Gradient Accumulation Comparison (5 Epochs) ===")
    print(f"Native Batch 256      | Epoch Losses: {losses_256} | Test Acc: {acc_256}%")
    print(f"Batch 64 x 4 Accum    | Epoch Losses: {losses_accum} | Test Acc: {acc_accum}%")

if __name__ == "__main__":
    main()