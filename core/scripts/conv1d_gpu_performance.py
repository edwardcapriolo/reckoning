#!/usr/bin/env python3
"""Benchmark the Wav2Vec2 Conv1D frontend on MPS or CUDA."""

import argparse
import json
import pathlib
import time

import torch


CONV_DIMENSIONS = [512, 512, 512, 512, 512, 512, 512]
CONV_KERNELS = [10, 3, 3, 3, 3, 2, 2]
CONV_STRIDES = [5, 2, 2, 2, 2, 2, 2]


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def stats(samples):
    ordered = sorted(samples)

    def percentile(fraction):
        index = min(len(ordered) - 1, max(0, int(fraction * len(ordered) + 0.999999) - 1))
        return ordered[index]

    seconds = sum(samples) / 1_000_000_000.0
    return {
        "count": len(samples),
        "mean_ms": seconds * 1000.0 / len(samples),
        "p50_ms": percentile(0.50) / 1_000_000.0,
        "p95_ms": percentile(0.95) / 1_000_000.0,
        "p99_ms": percentile(0.99) / 1_000_000.0,
        "calls_s": len(samples) / seconds,
    }


def benchmark(module, values, device, warmup, iterations):
    with torch.inference_mode():
        for _ in range(warmup):
            module(values)
        synchronize(device)
        samples = []
        for _ in range(iterations):
            synchronize(device)
            start = time.perf_counter_ns()
            module(values)
            synchronize(device)
            samples.append(time.perf_counter_ns() - start)
    return stats(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["mps", "cuda"], default=None)
    parser.add_argument("--seconds", type=float, default=1.0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--output", default="core/target/conv1d-python-gpu-performance.json")
    args = parser.parse_args()

    if args.device is None:
        if torch.backends.mps.is_available():
            args.device = "mps"
        elif torch.cuda.is_available():
            args.device = "cuda"
        else:
            parser.error("No MPS or CUDA device is available")
    device = torch.device(args.device)
    if device.type == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is unavailable")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    sample_count = round(args.seconds * 16_000)
    values = torch.randn(args.batch, 1, sample_count, dtype=torch.float32, device=device)
    layers = []
    current_channels = 1
    current_length = sample_count
    modules = []
    for layer, (out_channels, kernel, stride) in enumerate(
            zip(CONV_DIMENSIONS, CONV_KERNELS, CONV_STRIDES)):
        module = torch.nn.Conv1d(current_channels, out_channels, kernel, stride=stride,
                                 padding=0, dilation=1, groups=1, bias=False).to(device).eval()
        layer_input = torch.randn(args.batch, current_channels, current_length,
                                   dtype=torch.float32, device=device)
        layer_stats = benchmark(module, layer_input, device, args.warmup, args.iterations)
        current_length = (current_length - kernel) // stride + 1
        layers.append({
            "layer": layer,
            "input_shape": list(layer_input.shape),
            "output_shape": [args.batch, out_channels, current_length],
            "kernel": kernel,
            "stride": stride,
            "stats": layer_stats,
        })
        modules.append(module)
        current_channels = out_channels

    stack = torch.nn.Sequential(*modules).to(device).eval()
    stack_stats = benchmark(stack, values, device, args.warmup, args.iterations)
    report = {
        "engine": "pytorch-gpu",
        "device": str(device),
        "operation": "wav2vec2-conv1d-frontend",
        "sampling_rate": 16000,
        "seconds": args.seconds,
        "batch": args.batch,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "input_shape": list(values.shape),
        "frontend_output_shape": [args.batch, current_channels, current_length],
        "layers": layers,
        "stack": stack_stats,
    }
    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"python device={device} input={report['input_shape']} output={report['frontend_output_shape']} "
        f"stack_mean_ms={stack_stats['mean_ms']:.3f} stack_p50_ms={stack_stats['p50_ms']:.3f} "
        f"stack_p95_ms={stack_stats['p95_ms']:.3f} stack_calls_s={stack_stats['calls_s']:.1f} "
        f"output={output}"
    )


if __name__ == "__main__":
    main()
