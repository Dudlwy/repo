1. Goal

Evaluate symmetric manual quantization across bit widths, apply dynamic and static post-training quantization with the fbgemm backend on Fashion-MNIST, verify ONNX Runtime numerical agreement, compare compression variants across deployment tiers, and commit the Lab 4 project baseline.

2. Method

Set seeds (42) across Python, NumPy, and PyTorch, and use the fbgemm quantized backend. 
Manually quantize and dequantize a weight tensor symmetrically (zero-point 0, scale max(abs(w)) / qmax) at 8-bit, 4-bit, and 2-bit, comparing per-tensor and 8-bit per-channel MSE.  
Run post-training dynamic quantization and post-training static quantization (calibrated on 500 random training images) on Fashion-MNIST, measuring accuracy, model size, and median single-sample latency after one warm-up.   
Export the baseline model with torch.onnx.export, check output difference against ONNX Runtime within 1e-4, and measure ONNX Runtime latency.   
Combine pruning or distillation with quantization, build the 7-variant table and accuracy vs. latency/size plots, map variants to Cloud, Edge, Mobile, and TinyML budgets, and commit project/ deliverables plus report.md without code listings.   

3. Result

![alt text](results/task1.png)
4. Conclusion
Lowering bit width from 8-bit to 4-bit and 2-bit sharply increases weight reconstruction error, while per-channel scaling reduces MSE compared to per-tensor scaling by fitting each output channel's range independently.  
Static INT8 quantization shrinks model size and lowers CPU latency when calibrated on representative training images, whereas dynamic quantization preserves accuracy with minimal setup. 
Exporting to ONNX matches PyTorch outputs within 1e-4 for portable deployment, and combining compression methods helps fit stricter Edge, Mobile, and TinyML size and latency 
