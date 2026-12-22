#!/usr/bin/env python3
"""Generate deterministic PyTorch Conv1D reference tensors for Reckoning."""

import argparse
import json

import torch
import torch.nn.functional as functional


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--in-channels", type=int, default=4)
    parser.add_argument("--out-channels", type=int, default=6)
    parser.add_argument("--length", type=int, default=17)
    parser.add_argument("--kernel", type=int, default=3)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--padding", type=int, default=1)
    parser.add_argument("--dilation", type=int, default=1)
    parser.add_argument("--groups", type=int, default=2)
    args = parser.parse_args()

    if args.in_channels % args.groups != 0 or args.out_channels % args.groups != 0:
        parser.error("channels must be divisible by groups")

    torch.manual_seed(args.seed)
    input_values = torch.randn(args.batch, args.in_channels, args.length, dtype=torch.float32)
    weight = torch.randn(
        args.out_channels,
        args.in_channels // args.groups,
        args.kernel,
        dtype=torch.float32,
    )
    bias = torch.randn(args.out_channels, dtype=torch.float32)
    output = functional.conv1d(
        input_values,
        weight,
        bias,
        stride=args.stride,
        padding=args.padding,
        dilation=args.dilation,
        groups=args.groups,
    )

    print(json.dumps({
        "seed": args.seed,
        "input_shape": list(input_values.shape),
        "weight_shape": list(weight.shape),
        "bias_shape": list(bias.shape),
        "stride": args.stride,
        "padding": args.padding,
        "dilation": args.dilation,
        "groups": args.groups,
        "input": input_values.tolist(),
        "weight": weight.tolist(),
        "bias": bias.tolist(),
        "output": output.tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
