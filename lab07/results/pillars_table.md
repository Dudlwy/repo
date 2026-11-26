| Pillar | Baseline (~1M CNN) | Pruned Models | Distilled Student (~100k CNN) |
| :--- | :--- | :--- | :--- |
| Data | Full 60k Fashion-MNIST train/test split (`28x28`). | Same Fashion-MNIST split + 3-epoch mask-fixed fine-tuning. | Same Fashion-MNIST split; teacher soft targets ($T=4, \alpha=0.5$) enrich supervision. |
| Model | 1,174,090 params; 4597.79 KB dense. | Zeroed weights/filters lower active params; dense `.pt` stays large unless compressed. | 95,878 params; 380.91 KB dense (~10x smaller). |
| Compute | 117.663M MACs; 4.2516 ms median latency. | Unstructured masks rarely speed up dense CPU kernels; structured pruning cuts channel work. | 2.399M MACs; plain 0.4236 ms / KD 0.6982 ms median latency. |
| Energy | Train energy: None kWh. | Fine-tuning adds a short extra pass; inference energy tracks actual runtime. | Plain train: None kWh; KD train: None kWh. |
