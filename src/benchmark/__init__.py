"""
Benchmark package for comparing segmentation models.

Modules:
    dataset_registry  — load PANTHER / UW-Madison data loaders
    model_registry    — build SOTA and proposed models
    train_benchmark   — BenchmarkTrainer + CLI
    evaluate_benchmark — sliding-window evaluation
    count_parameters  — params / GFLOPs / latency profiling
    generate_report   — final comparison table + plots
"""
