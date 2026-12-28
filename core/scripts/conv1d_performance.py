#!/usr/bin/env python3
"""Benchmark PyTorch Conv1D using the Wav2Vec2 frontend shapes."""

import argparse
import json
import pathlib
import time

import torch


CONV_DIMENSIONS = [512, 512, 512, 512, 512, 512, 512]
CONV_KERNELS = [10, 3, 3, 3, 3, 2, 2]
CONV_STRIDES = [5, 2, 2, 2, 2, 2, 2]


def percentile(samples, fraction):
    ordered = sorted(samples)
    index = min(len(ordered) - 1, max(0, int(fraction * len(ordered) + 0.999999) - 1))
    return ordered[index]


def stats(samples):
    seconds = sum(samples) / 1_000_000_000.0
    return {
        "count": len(samples),
        "mean_ms": seconds * 1000.0 / len(samples),
        "p50_ms": percentile(samples, 0.50) / 1_000_000.0,
        "p95_ms": percentile(samples, 0.95) / 1_000_000.0,
        "p99_ms": percentile(samples, 0.99) / 1_000_000.0,
        "calls_s": len(samples) / seconds,
    }


def output_length(length, kernel, stride):
    return (length - kernel) // stride + 1


def benchmark(module, input_values, warmup, iterations):
    with torch.inference_mode():
        for _ in range(warmup):
            module(input_values)
        samples = []
        for _ in range(iterations):
            start = time.perf_counter_ns()
            module(input_values)
            samples.append(time.perf_counter_ns() - start)
    return stats(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output", default="core/target/conv1d-python-performance.json")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    sample_count = round(args.seconds * 16_000)
    input_values = torch.randn(args.batch, 1, sample_count, dtype=torch.float32)

    layers = []
    current_length = sample_count
    current_channels = 1
    modules = []
    for layer, (out_channels, kernel, stride) in enumerate(
            zip(CONV_DIMENSIONS, CONV_KERNELS, CONV_STRIDES)):
        module = torch.nn.Conv1d(
            current_channels,
            out_channels,
            kernel_size=kernel,
            stride=stride,
            padding=0,
            dilation=1,
            groups=1,
            bias=False,
        ).eval()
        layer_input = torch.randn(args.batch, current_channels, current_length, dtype=torch.float32)
        layer_stats = benchmark(module, layer_input, args.warmup, args.iterations)
        current_length = output_length(current_length, kernel, stride)
        layers.append({
            "layer": layer,
            "input_shape": list(layer_input.shape),
            "output_shape": [args.batch, out_channels, current_length],
            "kernel": kernel,
            "stride": stride,
            "parameters": sum(parameter.numel() for parameter in module.parameters()),
            "stats": layer_stats,
        })
        modules.append(module)
        current_channels = out_channels

    stack = torch.nn.Sequential(*modules).eval()
    stack_stats = benchmark(stack, input_values, args.warmup, args.iterations)
    report = {
        "engine": "pytorch-cpu",
        "operation": "wav2vec2-conv1d-frontend",
        "sampling_rate": 16000,
        "seconds": args.seconds,
        "batch": args.batch,
        "threads": torch.get_num_threads(),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "input_shape": list(input_values.shape),
        "frontend_output_shape": [args.batch, current_channels, current_length],
        "layers": layers,
        "stack": stack_stats,
    }
    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"python input={report['input_shape']} output={report['frontend_output_shape']} "
        f"layers={len(layers)} threads={report['threads']} "
        f"stack_mean_ms={stack_stats['mean_ms']:.3f} stack_p50_ms={stack_stats['p50_ms']:.3f} "
        f"stack_p95_ms={stack_stats['p95_ms']:.3f} stack_calls_s={stack_stats['calls_s']:.1f} "
        f"output={output}"
    )


if __name__ == "__main__":
    main()
