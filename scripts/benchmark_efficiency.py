import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
import torch.nn as nn

try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.equation_datamodule import EquationModule
from src.models.base_lightning_model import create_model
from src.utils.configs.training_config import build_configs

MODEL_DISPLAY_NAMES = {
    "fno": "Standard FNO",
    "cape_fno": "CAPE-FNO",
    "hyper_fno": "hpFNO",
    "late_fusion": "Late Fusion FNO (Ours)",
}

EQUATION_DISPLAY_NAMES = {
    "Burgers": "1D Burgers",
    "ShallowWater_2D": "2D Shallow-Water",
}


def count_parameters(model: nn.Module) -> Dict[str, int]:
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return {
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
    }


def measure_training_time_per_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    device: torch.device,
    epochs: int = 10,
    learning_rate: float = 1e-3,
) -> Dict[str, float]:
    """Measures average training wall-clock time per epoch over specified epochs."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    epoch_times: List[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(epochs):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start_time = time.perf_counter()

        for batch in train_loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            optimizer.zero_grad()

            pred = model(batch["input_state"], batch["parameter"], batch["x"])
            target = batch["target_state"]
            loss = loss_fn(pred, target)

            # Add auxiliary model-specific losses (e.g. CAPE embedding loss, Late Fusion sparsity loss)
            additional_losses = model.get_loss_components(pred, target, batch)
            for v in additional_losses.values():
                loss = loss + v

            loss.backward()
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        end_time = time.perf_counter()

        epoch_duration = end_time - start_time
        epoch_times.append(epoch_duration)

    avg_epoch_time = sum(epoch_times) / len(epoch_times)
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        if device.type == "cuda"
        else 0.0
    )

    return {
        "avg_train_time_per_epoch_s": avg_epoch_time,
        "total_train_time_s": sum(epoch_times),
        "peak_train_memory_mb": peak_mem_mb,
    }


def measure_inference_time(
    model: nn.Module,
    sample_batch: Dict[str, Any],
    device: torch.device,
    warmup_steps: int = 50,
    inference_steps: int = 200,
) -> Dict[str, float]:
    """Measures inference time in ms/step using torch.cuda.Event with batch size 1.

    Runs a 50-step warmup phase before timing 200 consecutive forward passes without gradient tracking.
    """
    model.eval()

    # Slice to batch size 1 across all matching tensor inputs
    batch_size = sample_batch["input_state"].shape[0]
    sample_bs1 = {
        k: v[0:1].to(device) if isinstance(v, torch.Tensor) and v.shape[0] == batch_size else (v.to(device) if isinstance(v, torch.Tensor) else v)
        for k, v in sample_batch.items()
    }

    input_state = sample_bs1["input_state"]
    parameter = sample_bs1["parameter"]
    x = sample_bs1["x"]

    if device.type == "cuda":
        # 50 warmup forward passes
        with torch.no_grad():
            for _ in range(warmup_steps):
                _ = model(input_state, parameter, x)
        torch.cuda.synchronize(device)

        # 200 timed consecutive forward passes
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        with torch.no_grad():
            start_event.record()
            for _ in range(inference_steps):
                _ = model(input_state, parameter, x)
            end_event.record()

        torch.cuda.synchronize(device)
        total_time_ms = start_event.elapsed_time(end_event)
        latency_ms_per_step = total_time_ms / inference_steps
    else:
        # Fallback for CPU
        with torch.no_grad():
            for _ in range(warmup_steps):
                _ = model(input_state, parameter, x)
            t0 = time.perf_counter()
            for _ in range(inference_steps):
                _ = model(input_state, parameter, x)
            t1 = time.perf_counter()
        latency_ms_per_step = ((t1 - t0) * 1000.0) / inference_steps

    return {
        "inference_time_ms_per_step": latency_ms_per_step,
        "inference_throughput_steps_per_s": 1000.0 / latency_ms_per_step if latency_ms_per_step > 0 else 0.0,
    }


def get_benchmark_model_config(equation: str, model_key: str):
    """Loads base config and merges overrides from the official benchmark YAML files."""
    import re
    from src.utils.configs.training_config import load_config
    
    resolved_model_name, model_config, _ = build_configs(equation, model_key)
    eq_clean = re.sub(r"[^a-zA-Z0-9]", "", equation.lower())
    yaml_candidates = [
        PROJECT_ROOT / f"configs/{eq_clean}_benchmark.yaml",
        PROJECT_ROOT / f"configs/{equation.lower()}_benchmark.yaml",
    ]
    for y_path in yaml_candidates:
        if y_path.exists():
            cfg = load_config(str(y_path))
            shared_model_params = cfg.get("shared", {}).get("model", {}).get("params", {})
            for exp in cfg.get("experiments", []):
                if exp["model"]["type"] == model_key or exp["name"] == model_key or (model_key == "late_fusion" and "late_fusion" in exp["name"]):
                    overrides = {**shared_model_params, **exp["model"].get("params", {})}
                    if "sweep" in exp:
                        for k, v in exp["sweep"].items():
                            p = k.split(".")[-1]
                            if p not in overrides and len(v) > 0:
                                overrides[p] = v[0]
                    model_config.update(overrides)
                    break
            break
    return resolved_model_name, model_config


def run_benchmark(
    equations: List[str],
    models: List[str],
    batch_sizes: Dict[str, int],
    epochs: int = 10,
    warmup_steps: int = 50,
    inference_steps: int = 200,
    output_dir: str = "outputs/benchmarks",
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, Any]:
    device = torch.device(device_str)
    print(f"=== Starting Computational Efficiency Benchmark on {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'}) ===")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict[str, Any]] = {}
    table_rows: List[Dict[str, Any]] = []

    for eq in equations:
        eq_display = EQUATION_DISPLAY_NAMES.get(eq, eq)
        batch_size = batch_sizes.get(eq, 128)
        print(f"\n==========================================")
        print(f"Dataset: {eq_display} (Batch Size = {batch_size})")
        print(f"==========================================")

        # Setup datamodule
        dm = EquationModule(
            data_dir=f"data/{eq}",
            equation=eq,
            batch_size_train=batch_size,
            num_workers=0,
        )
        dm.setup()
        train_loader = dm.train_dataloader()
        sample_batch = next(iter(train_loader))

        results[eq] = {}

        for model_key in models:
            model_display = MODEL_DISPLAY_NAMES.get(model_key, model_key)
            print(f"\nEvaluating: {model_display}...")

            resolved_model_name, model_config = get_benchmark_model_config(eq, model_key)
            print(f"  Configuration: {model_config}")
            
            # Clean GPU cache before initialization
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # 1. Parameter counts
            model = create_model(resolved_model_name, model_config).to(device)
            param_counts = count_parameters(model)

            # 2. Inference timing (warmup + 200 steps with batch size 1)
            infer_metrics = measure_inference_time(
                model=model,
                sample_batch=sample_batch,
                device=device,
                warmup_steps=warmup_steps,
                inference_steps=inference_steps,
            )

            # 3. Training time per epoch (averaged over 10 epochs)
            train_metrics = measure_training_time_per_epoch(
                model=model,
                train_loader=train_loader,
                device=device,
                epochs=epochs,
            )

            # Store results
            model_results = {
                "model_key": model_key,
                "model_name": model_display,
                "equation": eq,
                "trainable_parameters": param_counts["trainable_parameters"],
                "total_parameters": param_counts["total_parameters"],
                "train_time_per_epoch_s": round(train_metrics["avg_train_time_per_epoch_s"], 4),
                "inference_time_ms_per_step": round(infer_metrics["inference_time_ms_per_step"], 4),
                "peak_train_memory_mb": round(train_metrics["peak_train_memory_mb"], 2),
                "inference_throughput_steps_per_s": round(infer_metrics["inference_throughput_steps_per_s"], 2),
            }

            results[eq][model_key] = model_results

            table_rows.append({
                "Dataset": eq_display,
                "Model": model_display,
                "Trainable Params": f"{param_counts['trainable_parameters']:,}",
                "Training Time (s/epoch)": f"{train_metrics['avg_train_time_per_epoch_s']:.3f}",
                "Inference Latency (ms/step)": f"{infer_metrics['inference_time_ms_per_step']:.3f}",
                "Peak Memory (MB)": f"{train_metrics['peak_train_memory_mb']:.1f}",
            })

            print(f"  -> Trainable Params: {param_counts['trainable_parameters']:,}")
            print(f"  -> Training Time/epoch: {train_metrics['avg_train_time_per_epoch_s']:.3f} s")
            print(f"  -> Inference Time: {infer_metrics['inference_time_ms_per_step']:.3f} ms/step")
            print(f"  -> Peak Memory: {train_metrics['peak_train_memory_mb']:.1f} MB")

            # Clean up
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Create summary DataFrame
    df = pd.DataFrame(table_rows)

    print("\n" + "=" * 90)
    print("COMPUTATIONAL EFFICIENCY BENCHMARK SUMMARY")
    print("=" * 90)
    print(df.to_string(index=False))
    print("=" * 90)

    # Save structured JSON
    json_path = out_path / "computational_efficiency.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nStructured results saved to: {json_path}")

    # Save CSV
    csv_path = out_path / "computational_efficiency.csv"
    df.to_csv(csv_path, index=False)
    print(f"Summary table saved to: {csv_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Computational Efficiency Benchmark")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs to average")
    parser.add_argument("--warmup_steps", type=int, default=50, help="Warmup passes for inference")
    parser.add_argument("--inference_steps", type=int, default=200, help="Inference timing passes")
    parser.add_argument("--batch_size_1d", type=int, default=128, help="Batch size for 1D equations")
    parser.add_argument("--batch_size_2d", type=int, default=16, help="Batch size for 2D equations")
    parser.add_argument("--output_dir", type=str, default="outputs/benchmarks", help="Output directory")

    args = parser.parse_args()

    batch_sizes = {
        "Burgers": args.batch_size_1d,
        "ShallowWater_2D": args.batch_size_2d,
    }

    run_benchmark(
        equations=["Burgers", "ShallowWater_2D"],
        models=["fno", "cape_fno", "hyper_fno", "late_fusion"],
        batch_sizes=batch_sizes,
        epochs=args.epochs,
        warmup_steps=args.warmup_steps,
        inference_steps=args.inference_steps,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
