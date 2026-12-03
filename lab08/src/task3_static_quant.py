"""Task 3: Post-training static quantization calibrated on 500 training images."""

import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from common import (
    RESULTS_DIR,
    FashionCNN,
    benchmark_single_sample_latency_ms,
    evaluate_accuracy,
    get_fashion_mnist_loaders,
    get_file_size_kb,
    set_seeds,
)


class QuantizableFashionCNN(nn.Module):
    """Wrapper adding QuantStub/DeQuantStub and fuseable conv/bn/relu modules."""

    def __init__(self, base_model: FashionCNN):
        super().__init__()
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()

        self.conv1 = base_model.conv1
        self.bn1 = base_model.bn1
        self.relu1 = base_model.relu1
        self.pool1 = base_model.pool1

        self.conv2 = base_model.conv2
        self.bn2 = base_model.bn2
        self.relu2 = base_model.relu2
        self.pool2 = base_model.pool2

        self.flatten = base_model.flatten
        self.fc1 = base_model.fc1
        self.relu3 = base_model.relu3
        self.fc2 = base_model.fc2

    def fuse_model(self) -> None:
        torch.quantization.fuse_modules(
            self,
            [
                ["conv1", "bn1", "relu1"],
                ["conv2", "bn2", "relu2"],
                ["fc1", "relu3"],
            ],
            inplace=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.quant(x)
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.flatten(x)
        x = self.fc2(self.relu3(self.fc1(x)))
        x = self.dequant(x)
        return x


def calibrate_model(
    model: nn.Module, train_dataset, num_samples: int = 500, batch_size: int = 100
) -> None:
    """Run forward passes on `num_samples` random training images to observe activations."""
    indices = torch.randperm(len(train_dataset))[:num_samples].tolist()
    calib_loader = DataLoader(Subset(train_dataset, indices), batch_size=batch_size, shuffle=False)
    model.eval()
    with torch.no_grad():
        for images, _ in calib_loader:
            _ = model(images)


def run_static_quantization(
    baseline_model: FashionCNN, train_dataset, test_loader, sample_input: torch.Tensor
):
    """Prepare, calibrate on 500 random training images, and convert to static INT8."""
    backend = "fbgemm"
    torch.backends.quantized.engine = backend

    q_model = QuantizableFashionCNN(baseline_model).to("cpu").eval()
    q_model.fuse_model()
    q_model.qconfig = torch.quantization.get_default_qconfig(backend)

    prepared_model = torch.quantization.prepare(q_model, inplace=False)
    calibrate_model(prepared_model, train_dataset, num_samples=500, batch_size=100)
    static_quant_model = torch.quantization.convert(prepared_model, inplace=False)
    static_quant_model.eval()

    ckpt_path = RESULTS_DIR / "static_quant_model.pt"
    torch.save(static_quant_model.state_dict(), ckpt_path)

    acc = evaluate_accuracy(static_quant_model, test_loader, torch.device("cpu"))
    size_kb = get_file_size_kb(ckpt_path)
    latency_ms = benchmark_single_sample_latency_ms(
        lambda x: static_quant_model(x), sample_input, repeats=100
    )

    return {
        "backend": backend,
        "calibration_samples": 500,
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

    train_dataset, test_dataset, _, test_loader = get_fashion_mnist_loaders(batch_size=128)
    model = FashionCNN()
    baseline_path = RESULTS_DIR / "baseline_model.pt"
    if baseline_path.exists():
        model.load_state_dict(torch.load(baseline_path, map_location="cpu"))

    sample_input, _ = test_dataset[0]
    sample_input = sample_input.unsqueeze(0)

    metrics = run_static_quantization(model, train_dataset, test_loader, sample_input)
    print(
        f"[Static Quant | backend={metrics['backend']}, n={metrics['calibration_samples']}] "
        f"acc={metrics['accuracy']:.4f}, size={metrics['size_kb']:.2f} KB, "
        f"latency={metrics['latency_ms']:.4f} ms"
    )

    out_path = RESULTS_DIR / "task3_static_quant.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()