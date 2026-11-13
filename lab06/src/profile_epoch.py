import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model_utils import CNN, get_datasets, set_seed

def main():
    set_seed(42)
    train_dataset, _, _ = get_datasets()
    loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2)

    model = CNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # Manual phase timing across 1 epoch for exact share breakdown
    t_data, t_fwd, t_bwd, t_opt = 0.0, 0.0, 0.0, 0.0
    model.train()

    t0 = time.perf_counter()
    for X_b, y_b in loader:
        t_data += time.perf_counter() - t0

        t1 = time.perf_counter()
        optimizer.zero_grad()
        out = model(X_b)
        loss = criterion(out, y_b)
        t_fwd += time.perf_counter() - t1

        t2 = time.perf_counter()
        loss.backward()
        t_bwd += time.perf_counter() - t2

        t3 = time.perf_counter()
        optimizer.step()
        t_opt += time.perf_counter() - t3

        t0 = time.perf_counter()

    total = t_data + t_fwd + t_bwd + t_opt
    print("=== 1-Epoch Phase Share Breakdown ===")
    print(f"Data Loading : {t_data:.3f}s ({t_data/total*100:.1f}%)")
    print(f"Forward Pass : {t_fwd:.3f}s ({t_fwd/total*100:.1f}%)")
    print(f"Backward Pass: {t_bwd:.3f}s ({t_bwd/total*100:.1f}%)")
    print(f"Optimizer    : {t_opt:.3f}s ({t_opt/total*100:.1f}%)")

    # PyTorch Profiler operator table
    print("\n=== PyTorch Profiler Top Ops ===")
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        record_shapes=True
    ) as prof:
        for i, (X_b, y_b) in enumerate(loader):
            if i >= 10:
                break
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()

    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=10))

if __name__ == "__main__":
    main()