from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from benchmarks import BENCHMARKS, load_benchmark

THETA_200M = "weightspacelabs/theta-200M"


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="thetaforge", description="Run ThetaForge with Theta-200M.")
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="cifar10")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--theta-path", type=Path, help="load a local Theta pipeline")
    parser.add_argument("--theta-revision", help="pin the Hub checkpoint revision")
    parser.add_argument("--output-dir", type=Path, help="new directory for JSON and Safetensors")
    parser.add_argument(
        "--pilot", action="store_true",
        help="run crossover, mutation and gradient checks without test evaluation",
    )
    parser.add_argument("--seed", type=int, default=2001)
    parser.add_argument("--epochs", type=positive_int, default=5)
    parser.add_argument("--parent-epochs", type=positive_int, default=2)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--generations", type=positive_int, default=0)
    budget.add_argument("--search-seconds", type=positive_float, help="wall-clock seconds per search arm")
    parser.add_argument("--children", type=positive_int, default=4, help="children per generation")
    parser.add_argument("--alpha", type=float, default=0.5, help="contribution of the fitter parent")
    parser.add_argument("--mutation-rate", type=float, default=0.15, help="probability per coordinate")
    parser.add_argument("--mutation-scale", type=float, default=0.05, help="noise SD as a fraction of tensor RMS")
    parser.add_argument(
        "--hybrid-steps", type=positive_int, default=0,
        help="AdamW steps per latent child and per weight-only validation checkpoint",
    )
    parser.add_argument("--latent-lr", type=positive_float, default=0.01, help="hybrid latent AdamW learning rate")
    parser.add_argument("--weights-lr", type=positive_float, default=0.001, help="weight AdamW learning rate")
    args = parser.parse_args(argv)
    if not 0 <= args.seed <= 2**63 - 3:
        parser.error("--seed must be between 0 and 2^63 - 3")
    if not 0 <= args.alpha <= 1 or not 0 <= args.mutation_rate <= 1:
        parser.error("--alpha and --mutation-rate must be between 0 and 1")
    if not math.isfinite(args.mutation_scale) or args.mutation_scale < 0:
        parser.error("--mutation-scale must be finite and non-negative")
    if args.hybrid_steps and not (args.generations or args.search_seconds):
        parser.error("--hybrid-steps requires --generations or --search-seconds")
    if args.theta_path is not None and (args.theta_revision is not None or not args.theta_path.is_dir()):
        parser.error("--theta-path requires an existing directory and is exclusive with --theta-revision")
    if args.output_dir is not None and args.output_dir.exists():
        parser.error("--output-dir must be a new directory")

    try:
        import torch
        from safetensors.torch import save_file
        from theta import WeightSpacePipeline
    except ModuleNotFoundError as error:
        parser.exit(1, f"Missing dependency ({error.name}). Install ThetaForge with python -m pip install -e .\n")

    from evolution.population import SearchSettings
    from experiments.run import run_experiment

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requires an available CUDA device")
    checkpoint = str(args.theta_path) if args.theta_path else THETA_200M
    print(f"Loading {checkpoint} on {device}", file=sys.stderr)
    pipeline = WeightSpacePipeline.from_pretrained(checkpoint, revision=args.theta_revision).to(device)
    print(f"Loading {args.benchmark} and running the experiment", file=sys.stderr)
    benchmark = load_benchmark(args.benchmark)
    datasets = benchmark.load_datasets(args.data_dir, include_test=not args.pilot)
    search = SearchSettings(
        generations=args.generations,
        seconds=args.search_seconds,
        children=args.children,
        alpha=args.alpha,
        mutation_rate=args.mutation_rate,
        mutation_scale=args.mutation_scale,
        hybrid_steps=args.hybrid_steps,
        latent_lr=args.latent_lr,
        weights_lr=args.weights_lr,
    )
    report, winners = run_experiment(
        pipeline, datasets, device, args.seed, args.epochs, args.parent_epochs, args.batch_size, search,
        make_model=benchmark.build_model, pilot=args.pilot,
    )
    report["config"] = {
        "benchmark": args.benchmark,
        "seed": args.seed,
        "epochs": args.epochs,
        "parent_epochs": args.parent_epochs,
        "batch_size": args.batch_size,
        "checkpoint": checkpoint,
        "revision": getattr(pipeline.model.config, "_commit_hash", None) or args.theta_revision,
        "pilot": args.pilot,
        "device": device,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else platform.platform(),
        "versions": {package: version(package) for package in ("torch", "torchvision", "wsl-theta", "safetensors")},
        "search": asdict(search),
    }
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True)
        for name, weights in winners.items():
            tensors = {key: value.detach().cpu().contiguous() for key, value in weights.items()}
            save_file(tensors, args.output_dir / f"{name}.safetensors")
        (args.output_dir / "report.json").write_text(result, encoding="utf-8")
    print(result, end="")


if __name__ == "__main__":
    main()
