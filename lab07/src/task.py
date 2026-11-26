import copy
import gzip
import json
import os
import random
import statistics
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.prune as prune
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

try:
    from thop import profile as thop_profile
except ImportError:
    thop_profile = None

try:
    from codecarbon import EmissionsTracker
except ImportError:
    EmissionsTracker = None


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def median_ms(fn, repeats: int = 5, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def single_sample_latency_ms(model: nn.Module, sample: torch.Tensor, device: torch.device) -> float:
    model.eval()
    x = sample.unsqueeze(0).to(device)

    def _fwd():
        with torch.no_grad():
            _ = model(x)

    return median_ms(_fwd, repeats=100, warmup=1)


def count_params(model: nn.Module, nonzero_only: bool = False) -> int:
    if not nonzero_only:
        return sum(p.numel() for p in model.parameters())
    return sum((p != 0).sum().item() for p in model.parameters())


def save_sizes_kb(model: nn.Module, pt_path: Path):
    torch.save(model.state_dict(), pt_path)
    dense_kb = os.path.getsize(pt_path) / 1024.0
    gz_path = pt_path.with_suffix(pt_path.suffix + ".gz")
    with open(pt_path, "rb") as f_in, gzip.open(gz_path, "wb", compresslevel=6) as f_out:
        f_out.writelines(f_in)
    gz_kb = os.path.getsize(gz_path) / 1024.0
    gz_path.unlink(missing_ok=True)
    return round(dense_kb, 2), round(gz_kb, 2)


def get_macs_m(model: nn.Module, device: torch.device):
    if thop_profile is None:
        return None
    was_train = model.training
    model.eval()
    dummy = torch.zeros(1, 1, 28, 28, device=device)
    macs, _ = thop_profile(copy.deepcopy(model), inputs=(dummy,), verbose=False)
    if was_train:
        model.train()
    return round(macs / 1e6, 3)


def run_with_energy(fn, out_dir: Path, project: str):
    if EmissionsTracker is None:
        return fn(), None
    tracker = EmissionsTracker(
        project_name=project,
        output_dir=str(out_dir),
        save_to_file=False,
        log_level="error",
    )
    tracker.start()
    res = fn()
    emissions_kg = tracker.stop()
    kwh = getattr(tracker._total_energy, "kwh", None)
    return res, (kwh, emissions_kg)


class BaselineCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(256 * 7 * 7, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class StudentCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(48 * 7 * 7, 36),
            nn.ReLU(inplace=True),
            nn.Linear(36, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def get_dataloaders(batch_size: int = 128):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    train_ds = datasets.FashionMNIST(root="data", train=True, download=True, transform=tfm)
    test_ds = datasets.FashionMNIST(root="data", train=False, download=True, transform=tfm)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)
    return train_loader, test_loader, test_ds


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(dim=1) == y).sum().item()
            total += y.size(0)
    return correct / total


def train_ce(model: nn.Module, loader: DataLoader, device: torch.device, epochs: int = 10, lr: float = 1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()


def train_kd(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int = 10,
    lr: float = 1e-3,
    T: float = 4.0,
    alpha: float = 0.5,
):
    teacher.eval()
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    for _ in range(epochs):
        student.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                t_logits = teacher(x)
            s_logits = student(x)
            ce = F.cross_entropy(s_logits, y)
            kd = F.kl_div(
                F.log_softmax(s_logits / T, dim=-1),
                F.softmax(t_logits / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)
            loss = alpha * ce + (1.0 - alpha) * kd
            opt.zero_grad()
            loss.backward()
            opt.step()


def weight_targets(model: nn.Module):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            yield (m, "weight")


def apply_unstructured(model: nn.Module, sparsity: float, mode: str):
    if sparsity <= 0.0:
        return
    pairs = list(weight_targets(model))
    if mode == "global":
        prune.global_unstructured(pairs, pruning_method=prune.L1Unstructured, amount=sparsity)
    elif mode == "layer":
        for mod, name in pairs:
            prune.l1_unstructured(mod, name=name, amount=sparsity)


def apply_structured_l2(model: nn.Module, amount: float):
    if amount <= 0.0:
        return
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            prune.ln_structured(m, name="weight", amount=amount, n=2, dim=0)


def finalize_masks(model: nn.Module):
    for mod, name in weight_targets(model):
        if prune.is_pruned(mod):
            prune.remove(mod, name)


def main():
    set_seed(42)
    lab_dir = Path("lab07")
    res_dir = lab_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader, test_ds = get_dataloaders()
    sample_x, _ = test_ds[0]

    # Step 1: Train oversized baseline CNN (~1M params) and record metrics
    baseline = BaselineCNN().to(device)
    _, base_energy = run_with_energy(
        lambda: train_ce(baseline, train_loader, device, epochs=10, lr=1e-3),
        res_dir,
        "lab07_baseline",
    )
    base_acc = evaluate(baseline, test_loader, device)
    base_params = count_params(baseline)
    base_dense_kb, base_gz_kb = save_sizes_kb(baseline, res_dir / "baseline.pt")
    base_lat = single_sample_latency_ms(baseline, sample_x, device)
    base_macs = get_macs_m(baseline, device)

    baseline_summary = {
        "accuracy": round(base_acc, 4),
        "parameters": base_params,
        "dense_kb": base_dense_kb,
        "gzip_kb": base_gz_kb,
        "latency_ms": round(base_lat, 4),
        "macs_m": base_macs,
        "energy_kwh": base_energy[0] if base_energy else None,
        "emissions_kg": base_energy[1] if base_energy else None,
    }
    (res_dir / "baseline.json").write_text(json.dumps(baseline_summary, indent=2))

    # Step 2: Magnitude pruning (global & per-layer) + structured L2 pruning, fine-tune 3 epochs
    prune_rows = []
    for mode in ["global", "layer"]:
        for sp in [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]:
            set_seed(42)
            m = copy.deepcopy(baseline).to(device)
            apply_unstructured(m, sp, mode)
            if sp > 0.0:
                train_ce(m, train_loader, device, epochs=3, lr=5e-4)
            finalize_masks(m)
            acc = evaluate(m, test_loader, device)
            nz = count_params(m, nonzero_only=True)
            # Step 3: Measure latency and dense vs sparse-compressed size
            lat = single_sample_latency_ms(m, sample_x, device)
            d_kb, g_kb = save_sizes_kb(m, res_dir / "tmp_prune.pt")
            (res_dir / "tmp_prune.pt").unlink(missing_ok=True)
            prune_rows.append({
                "method": f"unstructured_{mode}",
                "sparsity": sp,
                "accuracy": round(acc, 4),
                "nonzero_params": nz,
                "dense_kb": d_kb,
                "gzip_kb": g_kb,
                "latency_ms": round(lat, 4),
            })

    for sp in [0.0, 0.10, 0.25, 0.50]:
        set_seed(42)
        m = copy.deepcopy(baseline).to(device)
        apply_structured_l2(m, sp)
        if sp > 0.0:
            train_ce(m, train_loader, device, epochs=3, lr=5e-4)
        finalize_masks(m)
        acc = evaluate(m, test_loader, device)
        nz = count_params(m, nonzero_only=True)
        # Step 3: Measure latency and dense vs sparse-compressed size
        lat = single_sample_latency_ms(m, sample_x, device)
        d_kb, g_kb = save_sizes_kb(m, res_dir / "tmp_prune.pt")
        (res_dir / "tmp_prune.pt").unlink(missing_ok=True)
        prune_rows.append({
            "method": "structured_l2",
            "sparsity": sp,
            "accuracy": round(acc, 4),
            "nonzero_params": nz,
            "dense_kb": d_kb,
            "gzip_kb": g_kb,
            "latency_ms": round(lat, 4),
        })

    prune_df = pd.DataFrame(prune_rows)
    prune_df.to_csv(res_dir / "pruning_results.csv", index=False)

    # Step 2 (cont.): Plot accuracy against sparsity for unstructured and structured pruning
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for method in ["unstructured_global", "unstructured_layer"]:
        sub = prune_df[prune_df["method"] == method]
        axes[0].plot(sub["sparsity"], sub["accuracy"], marker="o", label=method)
    axes[0].set_title("Magnitude Pruning: Accuracy vs. Sparsity")
    axes[0].set_xlabel("Sparsity")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    sub_s = prune_df[prune_df["method"] == "structured_l2"]
    axes[1].plot(sub_s["sparsity"], sub_s["accuracy"], marker="s", color="tab:green", label="structured_l2")
    axes[1].set_title("Structured L2 Pruning: Accuracy vs. Sparsity")
    axes[1].set_xlabel("Filter Removal Ratio")
    axes[1].set_ylabel("Test Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(res_dir / "sparsity_curves.png", dpi=150)
    plt.close(fig)

    # Step 4: Train ~100k student without teacher and with distillation (T=4, alpha=0.5)
    set_seed(42)
    plain_student = StudentCNN().to(device)
    _, plain_energy = run_with_energy(
        lambda: train_ce(plain_student, train_loader, device, epochs=10, lr=1e-3),
        res_dir,
        "lab07_student_plain",
    )
    plain_acc = evaluate(plain_student, test_loader, device)
    plain_dense_kb, plain_gz_kb = save_sizes_kb(plain_student, res_dir / "student_plain.pt")
    plain_lat = single_sample_latency_ms(plain_student, sample_x, device)
    stu_params = count_params(plain_student)
    stu_macs = get_macs_m(plain_student, device)

    set_seed(42)
    dist_student = StudentCNN().to(device)
    _, dist_energy = run_with_energy(
        lambda: train_kd(dist_student, baseline, train_loader, device, epochs=10, lr=1e-3, T=4.0, alpha=0.5),
        res_dir,
        "lab07_student_kd",
    )
    dist_acc = evaluate(dist_student, test_loader, device)
    dist_dense_kb, dist_gz_kb = save_sizes_kb(dist_student, res_dir / "student_kd.pt")
    dist_lat = single_sample_latency_ms(dist_student, sample_x, device)

    kd_summary = {
        "student_parameters": stu_params,
        "student_macs_m": stu_macs,
        "plain_student": {
            "accuracy": round(plain_acc, 4),
            "dense_kb": plain_dense_kb,
            "gzip_kb": plain_gz_kb,
            "latency_ms": round(plain_lat, 4),
            "energy_kwh": plain_energy[0] if plain_energy else None,
        },
        "distilled_student_T4_alpha0.5": {
            "accuracy": round(dist_acc, 4),
            "dense_kb": dist_dense_kb,
            "gzip_kb": dist_gz_kb,
            "latency_ms": round(dist_lat, 4),
            "energy_kwh": dist_energy[0] if dist_energy else None,
        },
    }
    (res_dir / "distillation.json").write_text(json.dumps(kd_summary, indent=2))

    # Step 5: Summarize by Ch. 9 efficiency pillars (data, model, compute, energy)
    pillars_table = [
        "| Pillar | Baseline (~1M CNN) | Pruned Models | Distilled Student (~100k CNN) |",
        "| :--- | :--- | :--- | :--- |",
        "| Data | Full 60k Fashion-MNIST train/test split (`28x28`). | Same Fashion-MNIST split + 3-epoch mask-fixed fine-tuning. | Same Fashion-MNIST split; teacher soft targets ($T=4, \\alpha=0.5$) enrich supervision. |",
        f"| Model | {base_params:,} params; {base_dense_kb} KB dense. | Zeroed weights/filters lower active params; dense `.pt` stays large unless compressed. | {stu_params:,} params; {dist_dense_kb} KB dense (~10x smaller). |",
        f"| Compute | {base_macs}M MACs; {round(base_lat, 4)} ms median latency. | Unstructured masks rarely speed up dense CPU kernels; structured pruning cuts channel work. | {stu_macs}M MACs; plain {round(plain_lat, 4)} ms / KD {round(dist_lat, 4)} ms median latency. |",
        f"| Energy | Train energy: {base_energy[0] if base_energy else 'N/A'} kWh. | Fine-tuning adds a short extra pass; inference energy tracks actual runtime. | Plain train: {plain_energy[0] if plain_energy else 'N/A'} kWh; KD train: {dist_energy[0] if dist_energy else 'N/A'} kWh. |",
    ]
    (res_dir / "pillars_table.md").write_text("\n".join(pillars_table) + "\n")

   
    print("Done. Baseline:", baseline_summary)
    print("Distillation:", kd_summary)


if __name__ == "__main__":
    main()