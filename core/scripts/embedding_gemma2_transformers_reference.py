#!/usr/bin/env python3
"""Generate direct Hugging Face Transformers references for EmbeddingGemma 2.

This intentionally bypasses Sentence Transformers. It runs the Transformers model,
mean-pools the projected token embeddings using the attention mask, then optionally
truncates and normalizes the result like the Java implementation.
"""

import argparse
import hashlib
import json
import pathlib
import struct

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast


DEFAULT_MODEL = pathlib.Path.home() / ".reckoning" / "google_embeddinggemma-2"
DEFAULT_CORPUS = pathlib.Path(__file__).parents[1] / "src" / "test" / "resources" / "embedding-showdown.jsonl"


def float_bits_sha256(values):
    digest = hashlib.sha256()
    for value in np.asarray(values, dtype=np.float32).reshape(-1):
        digest.update(struct.pack(">f", float(value)))
    return digest.hexdigest()


def read_cases(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def torch_normalize(values):
    normalized = torch.nn.functional.normalize(values.unsqueeze(0), p=2, dim=1)[0]
    norm = torch.linalg.vector_norm(values).item()
    return normalized, float(norm)


def summarize(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "dimension": int(values.size),
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "l2Norm": float(np.linalg.norm(values)),
        "floatBitsSha256": float_bits_sha256(values),
    }


def load_tokenizer(model_dir):
    try:
        return AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    except (AttributeError, ImportError):
        # Some Transformers releases cannot load this checkpoint's legacy
        # extra_special_tokens list. tokenizer.json is sufficient for text and
        # avoids the slow SentencePiece/protobuf fallback entirely.
        return PreTrainedTokenizerFast(
            tokenizer_file=str(model_dir / "tokenizer.json"),
            bos_token="<bos>",
            eos_token="<eos>",
            pad_token="<pad>",
            unk_token="<unk>",
        )


def reference_one(model, tokenizer, text, dimensions):
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        outputs = model(**encoded, return_dict=True)
    token_embeddings = outputs.last_hidden_state[0]
    attention = encoded["attention_mask"][0].to(token_embeddings.dtype)
    pooled = ((token_embeddings * attention.unsqueeze(-1)).sum(dim=0, dtype=torch.float32)
              / attention.sum(dtype=torch.float32)).to(token_embeddings.dtype)
    normalized, full_norm = torch_normalize(pooled)
    pooled_values = pooled.detach().cpu().numpy().astype(np.float32)
    normalized_values = normalized.detach().cpu().numpy().astype(np.float32)

    result = {
        "text": text,
        "tokenIds": [int(value) for value in encoded["input_ids"][0].tolist()],
        "tokenCount": int(attention.sum()),
        "projectedMean": pooled_values.tolist(),
        "projectedMeanStats": summarize(pooled_values),
        "embedding": normalized_values.tolist(),
        "embeddingStats": summarize(normalized_values),
        "fullProjectedL2Norm": full_norm,
    }
    if dimensions:
        for dimension in dimensions:
            if dimension > normalized.size:
                raise ValueError(f"requested dimension {dimension} exceeds {normalized.size}")
            truncated, truncated_norm = torch_normalize(pooled[:dimension])
            truncated_values = truncated.detach().cpu().numpy().astype(np.float32)
            result.setdefault("matryoshka", {})[str(dimension)] = {
                "embedding": truncated_values.tolist(),
                "stats": summarize(truncated_values),
                "projectedPrefixL2Norm": truncated_norm,
            }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=pathlib.Path, default=DEFAULT_MODEL)
    parser.add_argument("--corpus", type=pathlib.Path, default=DEFAULT_CORPUS)
    parser.add_argument("--text", action="append", help="Embed one text; may be repeated")
    parser.add_argument("--dimensions", type=int, nargs="+", default=[128, 256, 512, 768])
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--output", type=pathlib.Path,
                        default=pathlib.Path("core/target/embedding-gemma2-transformers-reference.json"))
    args = parser.parse_args()

    cases = [{"id": "text_" + str(index), "text": text} for index, text in enumerate(args.text)] \
        if args.text else read_cases(args.corpus)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    tokenizer = load_tokenizer(args.model_dir)
    model = AutoModel.from_pretrained(args.model_dir, local_files_only=True, dtype=dtype)
    model.eval()

    results = []
    for case in cases:
        result = reference_one(model, tokenizer, case["text"], args.dimensions)
        result["id"] = case["id"]
        results.append(result)

    report = {
        "engine": "transformers-python-direct",
        "model": str(args.model_dir),
        "dtype": args.dtype,
        "pooling": "mean_attention_mask",
        "normalized": True,
        "dimensions": args.dimensions,
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"cases": len(results), "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
