"""Task 4: Export model to ONNX, verify agreement within 1e-4, and benchmark ONNX Runtime."""

import json
import numpy as np
import onnxruntime as ort
import torch
from common import (
    RESULTS_DIR,
    FashionCNN,
    benchmark_single_sample_latency_ms,
    get_fashion_mnist_loaders,
    set_seeds,
)


def main() -> None:
    set_seeds(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    _, test_dataset, _, _ = get_fashion_mnist_loaders(batch_size=128)
    model = FashionCNN().to("cpu").eval()
    baseline_path = RESULTS_DIR / "baseline_model.pt"
    if baseline_path.exists():
        model.load_state_dict(torch.load(baseline_path, map_location="cpu"))

    sample_input, _ = test_dataset[0]
    dummy_input = sample_input.unsqueeze(0).to("cpu")
    onnx_path = RESULTS_DIR / "model.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )

    with torch.no_grad():
        torch_out = model(dummy_input).cpu().numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_out = session.run(None, {input_name: dummy_input.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    within_tol = bool(max_abs_diff < 1e-4)

    ort_latency_ms = benchmark_single_sample_latency_ms(
        lambda x: session.run(None, {input_name: x.numpy()})[0],
        dummy_input,
        repeats=100,
    )

    results = {
        "onnx_path": str(onnx_path),
        "opset_version": 17,
        "provider": "CPUExecutionProvider",
        "max_abs_diff": max_abs_diff,
        "tolerance": 1e-4,
        "matches_within_1e_4": within_tol,
        "onnx_runtime_latency_ms": ort_latency_ms,
    }

    print(
        f"[ONNX Export] max_abs_diff={max_abs_diff:.6e}, "
        f"matches_within_1e_4={within_tol}, ort_latency={ort_latency_ms:.4f} ms"
    )

    out_path = RESULTS_DIR / "task4_onnx_export.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()