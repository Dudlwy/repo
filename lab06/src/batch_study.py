import os
import time
import psutil
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from model_utils import CNN, get_datasets, evaluate, set_seed, RESULTS_DIR

def main():
    train_dataset, _, test_dataset = get_datasets()
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)
    batch_sizes = [32, 64, 128, 256, 512]
    records = []

    process = psutil.Process()

    for bs in batch_sizes:
        set_seed(42)
        loader = DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=2)
        model = CNN()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=1e-3)

        total_samples = 0
        peak_mem_mb = 0.0
        t0 = time.perf_counter()

        for epoch in range(5):
            model.train()
            for X_b, y_b in loader:
                optimizer.zero_grad()
                loss = criterion(model(X_b), y_b)
                loss.backward()
                optimizer.step()
                total_samples += X_b.size(0)

            mem_mb = process.memory_info().rss / (1024 * 1024)
            peak_mem_mb = max(peak_mem_mb, mem_mb)

        elapsed = time.perf_counter() - t0
        throughput = total_samples / elapsed
        acc = evaluate(model, test_loader)

        records.append({
            "batch_size": bs,
            "throughput_samples_s": round(throughput, 2),
            "peak_rss_mb": round(peak_mem_mb, 2),
            "test_acc_pct": round(acc, 2)
        })
        print(f"BS={bs:3d} | Throughput={throughput:7.2f} samples/s | Peak RSS={peak_mem_mb:6.2f} MB | Acc={acc:.2f}%")

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(RESULTS_DIR, "batch_study.csv"), index=False)

if __name__ == "__main__":
    main()