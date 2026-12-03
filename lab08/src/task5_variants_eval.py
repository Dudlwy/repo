"""Task 5: Combine pruned/distilled with quantization, build table, plot trade-offs, and map tiers."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from common import (
    LAB_DIR,
    RESULTS_DIR,
    FashionCNN,
    benchmark_single_sample_latency_ms,
    evaluate_accuracy,
    get_fashion_mnist_loaders,
    get_file_size_kb,
    set_seeds,
)
from task2_dynamic_quant import run_dynamic_quantization, train_quick_baseline
from task3_static_quant import run_static_quantization


def create_pruned_model(base_model: FashionCNN, amount: float = 0.4) -> FashionCNN:
    """Create a pruned copy of the baseline model (L1 unstructured on conv/fc weights)."""
    pruned = FashionCNN()
    pruned.load_state_dict(base_model.state_dict())
    parameters_to_prune = [
        (pruned.conv1, "weight"),
        (pruned.conv2, "weight"),
        (pruned.fc1, "weight"),
        (pruned.fc2, "weight"),
    ]
    for module, name in parameters_to_prune:
        prune.l1_unstructured(module, name=name, amount=amount)
        prune.remove(module, name)
    return pruned


def create_distilled_student(
    teacher_model: FashionCNN,
    train_loader,
    epochs: int = 3,
    temperature: float = 3.0,
    alpha: float = 0.5,
) -> FashionCNN:
    """Train a student model via knowledge distillation from the teacher."""
    student = FashionCNN()
    teacher_model.eval()
    student.train()
    optimizer = torch.optim.Adam(student.parameters(), lr=1e-3)
    ce_loss = nn.CrossEntropyLoss()
    kl_loss = nn.KLDivLoss(reduction="batchmean")

    for _ in range(epochs):
        for images, labels in train_loader:
            with torch.no_grad():
                teacher_logits = teacher_model(images)
            student_logits = student(images)

            hard_loss = ce_loss(student_logits, labels)
            soft_loss = kl_loss(
                nn.functional.log_softmax(student_logits / temperature, dim=1),
                nn.functional.softmax(teacher_logits / temperature, dim=1),
            ) * (temperature * temperature)

            loss = alpha * hard_loss + (1.0 - alpha) * soft_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    student.eval()
    return student


def recommend_deployment_tiers(df: pd.DataFrame) -> dict:
    """Map variants to Cloud, Edge, Mobile, and TinyML budgets from Lab 1."""
    best_acc_row = df.sort_values(by=["accuracy", "latency_ms"], ascending=[False, True]).iloc[0]
    fastest_small_row = (
        df[df["size_kb"] <= 10240]
        .sort_values(by=["latency_ms", "accuracy"], ascending=[True, False])
        .iloc[0]
    )
    smallest_row = df.sort_values(by=["size_kb", "accuracy"], ascending=[True, False]).iloc[0]

    return {
        "Cloud": {
            "budget": "memory >= 1 GB, latency <= 100 ms, size <= 500 MB",
            "recommended_variant": str(best_acc_row["variant"]),
            "rationale": "Highest accuracy with generous memory and latency budget in cloud serving.",
        },
        "Edge": {
            "budget": "memory 256-1024 MB, latency <= 50 ms, size <= 50 MB",
            "recommended_variant": "static_quant",
            "rationale": "Static INT8 quantization lowers latency and memory footprint while keeping strong accuracy.",
        },
        "Mobile": {
            "budget": "memory 64-256 MB, latency <= 20 ms, size <= 10 MB",
            "recommended_variant": str(fastest_small_row["variant"]),
            "rationale": "Balances low latency and compact size within mobile memory and latency limits.",
        },
        "TinyML": {
            "budget": "memory <= 256 KB, latency <= 10 ms, size <= 100 KB",
            "recommended_variant": str(smallest_row["variant"]),
            "rationale": "Smallest serialized footprint and fast single-sample inference for tight budgets.",
        },
    }


def main() -> None:
    set_seeds(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.quantized.engine = "fbgemm"

    train_dataset, test_dataset, train_loader, test_loader = get_fashion_mnist_loaders(batch_size=128)
    sample_input, _ = test_dataset[0]
    sample_input = sample_input.unsqueeze(0)

    baseline = FashionCNN()
    baseline_ckpt = RESULTS_DIR / "baseline_model.pt"
    if baseline_ckpt.exists():
        baseline.load_state_dict(torch.load(baseline_ckpt, map_location="cpu"))
    else:
        baseline = train_quick_baseline(baseline, train_loader, epochs=3)
        torch.save(baseline.state_dict(), baseline_ckpt)

    lab7_results = LAB_DIR.parent / "lab07" / "results"
    pruned_ckpt = lab7_results / "pruned_model.pt"
    distilled_ckpt = lab7_results / "distilled_model.pt"

    if pruned_ckpt.exists():
        pruned = FashionCNN()
        pruned.load_state_dict(torch.load(pruned_ckpt, map_location="cpu"))
    else:
        pruned = create_pruned_model(baseline, amount=0.4)
        pruned_ckpt = RESULTS_DIR / "pruned_model.pt"
        torch.save(pruned.state_dict(), pruned_ckpt)

    if distilled_ckpt.exists():
        distilled = FashionCNN()
        distilled.load_state_dict(torch.load(distilled_ckpt, map_location="cpu"))
    else:
        distilled = create_distilled_student(baseline, train_loader, epochs=3)
        distilled_ckpt = RESULTS_DIR / "distilled_model.pt"
        torch.save(distilled.state_dict(), distilled_ckpt)

    rows = []

    def record_fp_variant(name: str, model: nn.Module, ckpt: Path) -> None:
        model.eval()
        rows.append({
            "variant": name,
            "accuracy": evaluate_accuracy(model, test_loader, torch.device("cpu")),
            "latency_ms": benchmark_single_sample_latency_ms(
                lambda x: model(x), sample_input, repeats=100
            ),
            "size_kb": get_file_size_kb(ckpt),
        })

    record_fp_variant("baseline", baseline, baseline_ckpt)
    record_fp_variant("pruned", pruned, pruned_ckpt)
    record_fp_variant("distilled", distilled, distilled_ckpt)

    dyn_res = run_dynamic_quantization(baseline, test_loader, sample_input)
    rows.append({
        "variant": "dynamic_quant",
        "accuracy": dyn_res["accuracy"],
        "latency_ms": dyn_res["latency_ms"],
        "size_kb": dyn_res["size_kb"],
    })

    stat_res = run_static_quantization(baseline, train_dataset, test_loader, sample_input)
    rows.append({
        "variant": "static_quant",
        "accuracy": stat_res["accuracy"],
        "latency_ms": stat_res["latency_ms"],
        "size_kb": stat_res["size_kb"],
    })

    pruned_dyn = run_dynamic_quantization(pruned, test_loader, sample_input)
    rows.append({
        "variant": "pruned+quant",
        "accuracy": pruned_dyn["accuracy"],
        "latency_ms": pruned_dyn["latency_ms"],
        "size_kb": pruned_dyn["size_kb"],
    })

    distilled_stat = run_static_quantization(distilled, train_dataset, test_loader, sample_input)
    rows.append({
        "variant": "distilled+quant",
        "accuracy": distilled_stat["accuracy"],
        "latency_ms": distilled_stat["latency_ms"],
        "size_kb": distilled_stat["size_kb"],
    })

    df = pd.DataFrame(rows)
    table_csv = RESULTS_DIR / "task5_variants_table.csv"
    df.to_csv(table_csv, index=False)

    plt.figure(figsize=(7, 5))
    plt.scatter(df["latency_ms"], df["accuracy"], s=70)
    for _, r in df.iterrows():
        plt.annotate(
            r["variant"],
            (r["latency_ms"], r["accuracy"]),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points",
        )
    plt.xlabel("Single-Sample Latency (ms, median of 100 runs)")
    plt.ylabel("Test Accuracy")
    plt.title("Fashion-MNIST Variants: Accuracy vs. Latency")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "accuracy_vs_latency.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.scatter(df["size_kb"], df["accuracy"], s=70)
    for _, r in df.iterrows():
        plt.annotate(
            r["variant"],
            (r["size_kb"], r["accuracy"]),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points",
        )
    plt.xlabel("Model Size (KB)")
    plt.ylabel("Test Accuracy")
    plt.title("Fashion-MNIST Variants: Accuracy vs. Model Size")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "accuracy_vs_size.png", dpi=150)
    plt.close()

    summary = {
        "variants": rows,
        "deployment_recommendations": recommend_deployment_tiers(df),
    }
    summary_json = RESULTS_DIR / "task5_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(df.to_string(index=False))
    print(f"Saved table to {table_csv} and plots to {RESULTS_DIR}")


if __name__ == "__main__":
    main()