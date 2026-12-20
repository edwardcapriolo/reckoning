#!/usr/bin/env python3
"""Benchmark Spark-shaped broadcast multiply and add operations in PyTorch.

The default cases mirror the Java tensor2 broadcast tests. Each operation is
timed as an allocating expression, matching ``Lighter.multiply`` and
``Lighter.add`` rather than an in-place update.

Example:
    python scripts/compare_torch_spark_elementwise.py \
        --device cpu --warmups 20 --iterations 100 --output torch-elementwise.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch


@dataclass(frozen=True)
class Case:
    name: str
    left_shape: tuple[int, ...]
    right_shape: tuple[int, ...]


CASES = (
    Case("spark-1x8x64x256", (1, 8, 64, 256), (1, 1, 64, 256)),
    Case("spark-tail-2x4x17x33", (2, 4, 17, 33), (1, 1, 17, 33)),
    Case("spark-tail-3x7x31", (3, 7, 31), (1, 7, 31)),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, help="PyTorch CPU thread count")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def dtype_from_name(name: str) -> torch.dtype:
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(operation: str, left: torch.Tensor, right: torch.Tensor,
              warmups: int, iterations: int) -> float:
    function = torch.mul if operation == "multiply" else torch.add
    for _ in range(warmups):
        result = function(left, right)
        del result
    synchronize(left.device)

    start = time.perf_counter()
    for _ in range(iterations):
        result = function(left, right)
        del result
    synchronize(left.device)
    return time.perf_counter() - start


def rows_for_case(case: Case, dtype: torch.dtype, device: torch.device,
                  warmups: int, iterations: int, seed: int) -> Iterator[dict[str, object]]:
    generator = torch.Generator(device=device).manual_seed(seed)
    left = torch.randn(case.left_shape,
                       dtype=dtype, device=device, generator=generator)
    right = torch.randn(case.right_shape,
                        dtype=dtype, device=device, generator=generator)

    expected_shape = torch.broadcast_shapes(left.shape, right.shape)
    for operation in ("multiply", "add"):
        result = torch.mul(left, right) if operation == "multiply" else torch.add(left, right)
        if tuple(result.shape) != expected_shape:
            raise AssertionError(f"{operation} produced {tuple(result.shape)}, expected {expected_shape}")
        del result

        elapsed = benchmark(operation, left, right, warmups, iterations)
        mean_ms = elapsed * 1000.0 / iterations
        elements = 1
        for dimension in expected_shape:
            elements *= dimension
        bytes_touched = elements * torch.tensor([], dtype=dtype).element_size() * 3
        rows_for_operation = {
            "case": case.name,
            "operation": operation,
            "device": str(device),
            "dtype": str(dtype).removeprefix("torch."),
            "left_shape": "x".join(map(str, left.shape)),
            "right_shape": "x".join(map(str, right.shape)),
            "result_shape": "x".join(map(str, expected_shape)),
            "warmups": warmups,
            "iterations": iterations,
            "mean_ms": f"{mean_ms:.6f}",
            "elements_per_second": f"{elements / (elapsed / iterations):.3f}",
            "gb_per_second": f"{bytes_touched / (elapsed / iterations) / 1e9:.3f}",
        }
        yield rows_for_operation


def main() -> None:
    args = parse_args()
    if args.warmups < 0 or args.iterations <= 0:
        raise SystemExit("--warmups must be non-negative and --iterations must be positive")

    device = torch.device(args.device)
    dtype = dtype_from_name(args.dtype)
    if args.threads is not None:
        if args.threads <= 0:
            raise SystemExit("--threads must be positive")
        torch.set_num_threads(args.threads)
    rows: list[dict[str, object]] = []
    for index, case in enumerate(CASES):
        rows.extend(rows_for_case(case, dtype, device, args.warmups, args.iterations, args.seed + index))

    fields = list(rows[0])
    destination = None
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        destination = args.output.open("w", newline="")
    try:
        writer = csv.DictWriter(destination or sys.stdout, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if destination:
            destination.close()


if __name__ == "__main__":
    main()
