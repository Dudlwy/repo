import os
import time
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from model_utils import get_datasets, set_seed, RESULTS_DIR

def main():
    set_seed(42)
    train_dataset, _, _ = get_datasets()
    worker_counts = [0, 1, 2, 4, 8]
    median_times = []

    print("=== Num Workers Benchmark (1 warmup + 5 runs per epoch) ===")
    for w in worker_counts:
        loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=w)
        # Warmup
        for _ in loader:
            pass

        run_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in loader:
                pass
            run_times.append(time.perf_counter() - t0)

        med = np.median(run_times)
        median_times.append(med)
        print(f"num_workers={w} | Median Epoch DataLoad Time: {med:.4f}s")

    plt.figure(figsize=(6, 4))
    plt.plot(worker_counts, median_times, marker='o')
    plt.xlabel("num_workers")
    plt.ylabel("Median Epoch Load Time (s)")
    plt.title("DataLoader Throughput vs. num_workers")
    plt.xticks(worker_counts)
    plt.grid(True)
    plt.savefig(os.path.join(RESULTS_DIR, "workers_benchmark.png"))
    plt.close()
    print(f"Plot saved to {RESULTS_DIR}/workers_benchmark.png")

if __name__ == "__main__":
    main()