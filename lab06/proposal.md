# Individual Project Proposal: Systems-Optimized Vibe & Trope Book Recommender

* **Student Name:** Sean D Mashava
* **Student ID:** 73484

---

## 1. Problem Statement
Standard book recommenders rely heavily on broad genres or global popularity, missing fine-grained reading moods and tropes (such as *slow-burn*, *unreliable narrator*, or *found family*) while overlooking training-pipeline bottlenecks and edge deployment limits. This project builds a Vibe & Trope Book Recommender trained through a reproducible, YAML-driven, profiled PyTorch pipeline with MLflow tracking, checkpoint recovery, knowledge distillation, and structured compression for fast local inference.

## 2. Dataset
* **Name:** Goodbooks-10k Dataset (public benchmark containing 10,000 books, 53,424 users, ~6 million 1–5 star ratings in `ratings.csv`, ~1 million `to_read` interactions, book metadata in `books.csv`, and user shelf/tag counts in `book_tags.csv` and `tags.csv`).
* **Split:** 80% Training, 10% Validation, 10% Test split (with deterministic seeding).
* **Preprocessing:** Clean noisy utility shelves, construct weighted trope-tag and collaborative features per book, and prepare DataLoaders supporting configurable `num_workers` (`[0, 1, 2, 4, 8]`), batch sizes (`[32, 64, 128, 256, 512]`), and gradient accumulation.

## 3. Success Metric
* **Primary Metric:** **NDCG@10 ≥ 0.70** on the held-out test set.
* **Secondary Metrics:** **Hit Rate@10**, training throughput (samples/s) and peak memory across batch sizes, `torch.profiler` stage breakdown (data loading, forward, backward, optimizer step), and comparison of distilled vs. standalone student and structured vs. unstructured pruning.

## 4. Deployment Constraints
To run locally on an edge or mobile CPU with minimal footprint and responsive interaction, the deployed model and item representations must satisfy:
* **Latency:** **≤ 50 ms** per recommendation/scoring query on target CPU (evaluated with contiguous tensors and traced/compiled or quantized execution).
* **Model Size:** **≤ 5 MB** total on disk for serialized model weights and item embeddings.

## 5. Planned Optimization
The pipeline is controlled by a single YAML configuration with fixed seeds, checkpointing (including interrupt-and-resume from epoch 3), MLflow logging (params, metrics, artifacts), and systematic comparisons of learning-rate schedules (`StepLR`, `CosineAnnealingLR`, `ReduceLROnPlateau`) and optimizers (`Adam` vs. `SGD + momentum`). Compression combines:
* **Knowledge Distillation:** Distill a larger teacher recommender into a compact student model using combined task loss and temperature-scaled KL divergence (`T = 4`, `α = 0.5`), comparing against a student trained from scratch.
* **Structured Pruning & INT8 Quantization:** Contrast unstructured magnitude pruning (and why unstructured sparsity rarely accelerates dense CPU kernels) against structured L2-norm pruning and INT8 quantization to keep total artifact size **≤ 5 MB** and inference latency **≤ 50 ms**.