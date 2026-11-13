1. Goal

To refactor the Lab 3 Fashion-MNIST Convolutional Neural Network (CNN) into a reproducible, YAML-driven training pipeline with MLflow experiment tracking, profile epoch bottlenecks, evaluate worker-count, batch-size, optimizer, and scheduler trade-offs, verify gradient accumulation and checkpoint resumption, and submit an individual project proposal.

2. Method

We used the Lab 3 two-layer CNN on Fashion-MNIST (55,000 train, 5,000 validation, 10,000 test) with seed 42. Training hyperparameters were loaded from a single YAML configuration file, and all metrics and checkpoints were logged via MLflow. We profiled one training epoch using torch.profiler, benchmarked num_workers (0, 1, 2, 4, 8) over 5 timed runs after warm-up, swept batch sizes (32, 64, 128, 256, 512) over 5 epochs, compared Adam and SGD with momentum across StepLR, CosineAnnealingLR, and ReduceLROnPlateau over 10 epochs, verified gradient accumulation (64x4 vs. 256), and tested checkpoint resumption at epoch 3.

3. Results
![alt text](results/checkpoints/image.png)
![alt text](results/checkpoints/image1.png)
4. Conclusion

Optimal worker count eliminates I/O stalls: Increasing num_workers from 0 to 2-4 overlaps data loading with computation, whereas 8 workers adds multiprocessing overhead on small 28x28 tensors without further throughput gains.

Batch scaling and gradient accumulation: Larger batch sizes increase sample throughput (samples/s) by reducing per-step Python overhead, and gradient accumulation (64x4) replicates large-batch optimization under smaller memory footprints.

Reproducibility and fault tolerance: Driving experiments from a single YAML config with MLflow tracking guarantees exact reproducibility, while saving both model and optimizer states ensures smooth recovery from mid-training interruptions.