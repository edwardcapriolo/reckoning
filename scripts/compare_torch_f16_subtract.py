#!/usr/bin/env python3
"""Print PyTorch's exact F16 result for the failing Spark-style max/subtract case."""

import torch
import torch.nn.functional as F


def f16_bits(tensor: torch.Tensor) -> list[str]:
    return [f"{int(value) & 0xFFFF:04x}" for value in tensor.contiguous().view(torch.int16).flatten().tolist()]


def main() -> None:
    columns = torch.arange(67, dtype=torch.int32)
    # Mirrors TorchAttentionSoftmaxTest's row-0 F32 calculation before storing scores as F16.
    values_f32 = ((columns * 13) % 101 - 50).to(torch.float32) * torch.tensor(1.7, dtype=torch.float32)
    scores = values_f32.to(torch.float16).unsqueeze(0)

    maximum = scores.max(dim=-1, keepdim=True)
    shifted_operator = scores - maximum.values
    shifted_named = torch.sub(scores, maximum.values)
    assert torch.equal(shifted_operator, shifted_named)

    softmax_f32 = F.softmax(shifted_operator, dim=-1, dtype=torch.float32)
    probabilities = softmax_f32.to(scores.dtype)

    column = 9
    print(f"torch_version={torch.__version__}")
    print(f"scores_shape={tuple(scores.shape)} scores_dtype={scores.dtype}")
    print(f"max_values_shape={tuple(maximum.values.shape)} max_values_dtype={maximum.values.dtype}")
    print(f"max_indices_shape={tuple(maximum.indices.shape)} max_indices_dtype={maximum.indices.dtype}")
    print(f"scores[0,{column}]={scores[0, column].item()!r} bits={f16_bits(scores[0, column:column + 1])[0]}")
    print(f"max_values[0,0]={maximum.values[0, 0].item()!r} bits={f16_bits(maximum.values)[0]}")
    print(f"max_indices[0,0]={maximum.indices[0, 0].item()}")
    print(f"shifted[0,{column}]={shifted_operator[0, column].item()!r} bits={f16_bits(shifted_operator[0, column:column + 1])[0]}")
    print(f"softmax_f32[0,{column}]={softmax_f32[0, column].item()!r}")
    print(f"probabilities_f16[0,{column}]={probabilities[0, column].item()!r} bits={f16_bits(probabilities[0, column:column + 1])[0]}")
    print(f"probabilities_sum={probabilities.float().sum(dim=-1).item()!r}")
    print(f"scores_f16_bits={f16_bits(scores)}")


if __name__ == "__main__":
    main()
