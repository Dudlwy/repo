"""Task 2: Post-training dynamic quantization using fbgemm backend."""

import json
import torch
import torch.nn as nn
from common import (
    RESULTS_DIR,
    FashionCNN,
    benchmark_single_sample_latency_ms,
    evaluate_accuracy,
    get_fashion_mnist_loaders,
    get_file_size_kb,
    set_seeds,
)


def train_quick_baseline(model: nn.Module, train_loader, epochs: int = 3) -> nn.Module:
    """Train a quick baseline if no saved baseline checkpoint exists yet."""
    device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
    return model


def run_dynamic_quantization(baseline_model: nn.Module, test_loader, sample_input: torch.Tensor):
    """Apply dynamic quantization (qint8 on nn.Linear) with fbgemm backend."""
    backend = "fbgemm"
    torch.backends.quantized.engine = backend
    model_fp32 = baseline_model.to("cpu").eval()

    quant_model = torch.quantization.quantize_dynamic(
        model_fp32,
        {nn.Linear},
        dtype=torch.qint8,
    )
    quant_model.eval()

    ckpt_path = RESULTS_DIR / "dynamic_quant_model.pt"
    torch.save(quant_model.state_dict(), ckpt_path)

    acc = evaluate_accuracy(quant_model, test_loader, torch.device("cpu"))
    size_kb = get_file_size_kb(ckpt_path)
    latency_ms = benchmark_single_sample_latency_ms(
        lambda x: quant_model(x), sample_input, repeats=100
    )

    return {
        "backend": backend,
        "accuracy": acc,
        "size_kb": size_kb,
        "size_mb": size_kb / 1024.0,
        "latency_ms": latency_ms,
        "checkpoint": str(ckpt_path),
    }


def main() -> None:
    set_seeds(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.quantized.engine = "fbgemm"

    _, test_dataset, train_loader, test_loader = get_fashion_mnist_loaders(batch_size=128)
    model = FashionCNN()
    baseline_path = RESULTS_DIR / "baseline_model.pt"
    if baseline_path.exists():
        model.load_state_dict(torch.load(baseline_path, map_location="cpu"))
    else:
        model = train_quick_baseline(model, train_loader, epochs=3)
        torch.save(model.state_dict(), baseline_path)

    sample_input, _ = test_dataset[0]
    sample_input = sample_input.unsqueeze(0)

    metrics = run_dynamic_quantization(model, test_loader, sample_input)
    print(
        f"[Dynamic Quant | backend={metrics['backend']}] "
        f"acc={metrics['accuracy']:.4f}, size={metrics['size_kb']:.2f} KB, "
        f"latency={metrics['latency_ms']:.4f} ms"
    )

    out_path = RESULTS_DIR / "task2_dynamic_quant.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()