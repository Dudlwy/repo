import time
import torch
import numpy as np

def inspect_and_benchmark_pytorch():
    print("=== Task 6: PyTorch Graph, Execution Modes & Contiguity ===")

    class SmallModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(64, 128),
                torch.nn.ReLU(),
                torch.nn.Linear(128, 10)
            )
        def forward(self, x):
            return self.net(x)

    model = SmallModel().eval()
    x = torch.randn(256, 64)

    # Tensor Inspection
    print(f"Tensor Shape: {x.shape} | Dtype: {x.dtype} | Contiguous: {x.is_contiguous()}")

    # 1. Eager Execution Timing
    for _ in range(5): _ = model(x) # Warm-up
    eager_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(100): _ = model(x)
        eager_times.append(time.perf_counter() - t0)

    # 2. Traced Execution Timing
    traced_model = torch.jit.trace(model, x)
    for _ in range(5): _ = traced_model(x) # Warm-up
    traced_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(100): _ = traced_model(x)
        traced_times.append(time.perf_counter() - t0)

    # 3. Compiled Execution Timing
    try:
        compiled_model = torch.compile(model)
        for _ in range(5): _ = compiled_model(x) # Warm-up
        compiled_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(100): _ = compiled_model(x)
            compiled_times.append(time.perf_counter() - t0)
        med_compiled = float(np.median(compiled_times))
    except Exception:
        med_compiled = float('nan')

    med_eager = float(np.median(eager_times))
    med_traced = float(np.median(traced_times))

    print(f"Eager Median Time:    {med_eager * 1000:.4f} ms")
    print(f"Traced Median Time:   {med_traced * 1000:.4f} ms")
    if not np.isnan(med_compiled):
        print(f"Compiled Median Time: {med_compiled * 1000:.4f} ms")

    # Contiguity Benchmark
    print("\n--- Contiguity Performance Impact ---")
    large_tensor = torch.randn(4000, 4000)
    contig_tensor = large_tensor
    non_contig_tensor = large_tensor.t() # Transpose creates a non-contiguous view

    print(f"Contig Tensor is_contiguous:     {contig_tensor.is_contiguous()}")
    print(f"Non-Contig Tensor is_contiguous: {non_contig_tensor.is_contiguous()}")

    # Warm-up
    _ = torch.sum(contig_tensor, dim=1)
    _ = torch.sum(non_contig_tensor, dim=1)

    c_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(20): _ = torch.sum(contig_tensor, dim=1)
        c_times.append(time.perf_counter() - t0)

    nc_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(20): _ = torch.sum(non_contig_tensor, dim=1)
        nc_times.append(time.perf_counter() - t0)

    med_c = float(np.median(c_times))
    med_nc = float(np.numpy.median(nc_times) if hasattr(np, 'numpy') else np.median(nc_times))

    print(f"Contiguous Operation Time:     {med_c * 1000:.4f} ms")
    print(f"Non-Contiguous Operation Time: {med_nc * 1000:.4f} ms")
    print(f"Overhead penalty:              {((med_nc / med_c) - 1.0) * 100:.2f}% slower\n")

if __name__ == "__main__":
    inspect_and_benchmark_pytorch()