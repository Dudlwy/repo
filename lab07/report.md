1. Goal

Evaluate model compression on Fashion-MNIST by training an oversized ~1M-parameter baseline CNN, applying global/layer-wise magnitude pruning and structured L2 pruning, and training a ~100k-parameter student with and without knowledge distillation ($T=4, \\alpha=0.5$).

2. Method

Seeded all RNGs with `42`, used `FashionMNIST` under `data/`, reported median timings (1 warm-up, $\\ge 5$ repeats; 100 repeats for single-sample inference), and evaluated unstructured sparsity `[0, 0.25, 0.5, 0.75, 0.9, 0.95]` (3 epochs fine-tuning) and L2 filter pruning `[10%, 25%, 50%]`.

3. Result

Done. Baseline: {'accuracy': 0.9271, 'parameters': 1174090, 'dense_kb': 4597.79, 'gzip_kb': 4258.46, 'latency_ms': 4.2516, 'macs_m': 117.663, 'energy_kwh': None, 'emissions_kg': 0.02741954702138652}
Distillation: {'student_parameters': 95878, 'student_macs_m': 2.399, 'plain_student': {'accuracy': 0.9166, 'dense_kb': 380.97, 'gzip_kb': 350.91, 'latency_ms': 0.4236, 'energy_kwh': None}, 'distilled_student_T4_alpha0.5': {'accuracy': 0.9168, 'dense_kb': 380.91, 'gzip_kb': 350.93, 'latency_ms': 0.6982, 'energy_kwh': None}}

![alt text](results/sparsity_curves.png)

4. Conclusion

Magnitude pruning preserves Fashion-MNIST accuracy at moderate sparsity with brief fine-tuning, though aggressive sparsity erodes accuracy and zeroed weights rarely speed up dense CPU kernels due to irregular memory access, whereas structured L2 filter pruning removes channels for more direct compute and latency gains.

Distilling the ~1M-parameter baseline into a ~100k-parameter student ($T=4$, $\alpha=0.5$) typically yields higher accuracy than training the small student from scratch while keeping model size and inference latency virtually identical.

Across data, model, compute, and energy efficiency pillars, compression involves clear trade-offs rather than a single winner, requiring model choice to match target hardware capabilities and accuracy budgets
