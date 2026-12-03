"""Task 1: Manual symmetric quantization at 8-bit, 4-bit, and 2-bit; per-tensor vs per-channel."""

import json
import torch
from common import RESULTS_DIR, FashionCNN, set_seeds


def quantize_dequantize_symmetric_per_tensor(tensor: torch.Tensor, bits: int):
    """Symmetric per-tensor quantization with zero-point 0 and scale max(|w|)/qmax."""
    qmax = (1 << (bits - 1)) - 1
    max_abs = tensor.abs().max().item()
    scale = max_abs / qmax if max_abs > 0 else 1.0
    q_tensor = torch.clamp(torch.round(tensor / scale), min=-qmax, max=qmax).to(torch.int32)
    dequant_tensor = q_tensor.to(torch.float32) * scale
    mse = torch.mean((tensor - dequant_tensor) ** 2).item()
    return {
        "bits": bits,
        "qmax": qmax,
        "scale": scale,
        "mse": mse,
    }


def quantize_dequantize_symmetric_per_channel(tensor: torch.Tensor, bits: int = 8, dim: int = 0):
    """Symmetric per-channel quantization along `dim` with zero-point 0."""
    qmax = (1 << (bits - 1)) - 1
    reduce_dims = [i for i in range(tensor.ndim) if i != dim]
    max_abs = tensor.abs().amax(dim=reduce_dims, keepdim=True)
    scales = torch.where(max_abs > 0, max_abs / qmax, torch.ones_like(max_abs))
    q_tensor = torch.clamp(torch.round(tensor / scales), min=-qmax, max=qmax).to(torch.int32)
    dequant_tensor = q_tensor.to(torch.float32) * scales
    mse = torch.mean((tensor - dequant_tensor) ** 2).item()
    return {
        "bits": bits,
        "qmax": qmax,
        "dim": dim,
        "mean_scale": scales.mean().item(),
        "mse": mse,
    }


def main() -> None:
    set_seeds(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model = FashionCNN()
    baseline_ckpt = RESULTS_DIR / "baseline_model.pt"
    if baseline_ckpt.exists():
        model.load_state_dict(torch.load(baseline_ckpt, map_location="cpu"))

    weight = model.conv2.weight.detach().clone().to(torch.float32)

    results = {
        "tensor_name": "conv2.weight",
        "tensor_shape": list(weight.shape),
        "per_tensor": {},
        "per_channel_8bit": {},
    }

    for bits in (8, 4, 2):
        res = quantize_dequantize_symmetric_per_tensor(weight, bits=bits)
        results["per_tensor"][f"{bits}bit"] = res
        print(f"[Per-Tensor {bits}-bit] scale={res['scale']:.6e}, MSE={res['mse']:.6e}")

    per_ch_8 = quantize_dequantize_symmetric_per_channel(weight, bits=8, dim=0)
    results["per_channel_8bit"] = per_ch_8
    print(
        f"[Per-Channel 8-bit dim=0] mean_scale={per_ch_8['mean_scale']:.6e}, "
        f"MSE={per_ch_8['mse']:.6e}"
    )

    out_path = RESULTS_DIR / "task1_manual_quant.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()