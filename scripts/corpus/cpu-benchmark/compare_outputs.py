"""Numerical agreement only; this does not evaluate retrieval relevance."""
import json
import argparse
import pathlib
import hashlib
import numpy as np

root = pathlib.Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--int8-prefix", default="benchmark-int8")
parser.add_argument("--fp32-prefix", default="benchmark-fp32")
parser.add_argument("--out", default="precision-comparison.json")
args = parser.parse_args()
int8_receipt = json.loads((root / (args.int8_prefix + ".json")).read_text())
fp32_receipt = json.loads((root / (args.fp32_prefix + ".json")).read_text())
for key in ["model", "model_revision", "dimensions", "pooling", "normalization", "passage_prefix", "query_prefix"]:
    if int8_receipt[key] != fp32_receipt[key]:
        raise ValueError(f"Reference model contract mismatch: {key}")
if int8_receipt["sample"]["sample_sha256"] != fp32_receipt["sample"]["sample_sha256"]:
    raise ValueError("Passage samples differ")
if int8_receipt["runs"][-1]["batch_size"] != fp32_receipt["runs"][-1]["batch_size"]:
    raise ValueError("Reference comparisons must use the same batch size")
int8 = np.load(root / (args.int8_prefix + "-sample-vectors.npy"), allow_pickle=False)
fp32 = np.load(root / (args.fp32_prefix + "-sample-vectors.npy"), allow_pickle=False)
if len(int8) != len(fp32):
    raise ValueError("Reference comparisons must use the same number of passages")
query_int8 = np.load(root / (args.int8_prefix + "-query-vectors.npy"), allow_pickle=False)
query_fp32 = np.load(root / (args.fp32_prefix + "-query-vectors.npy"), allow_pickle=False)
for a, b in [(int8, fp32), (query_int8, query_fp32)]:
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 768:
        raise ValueError("Vector shapes differ or are not native 768D")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite vectors")
    if (np.linalg.norm(a, axis=1) == 0).any() or (np.linalg.norm(b, axis=1) == 0).any():
        raise ValueError("Zero vectors")


def cosine_report(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    values = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return {"n": len(values), "mean": float(values.mean()),
            "min": float(values.min()), "p05": float(np.percentile(values, 5)),
            "max": float(values.max())}


qi, qf = query_int8[:3], query_fp32[:3]
score_int8 = qi @ int8.T
score_fp32 = qf @ fp32.T
k = min(10, len(fp32))
overlaps = [len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k
            for a, b in zip(score_int8, score_fp32)]
report = {
    "reference": "Pinned official intfloat/multilingual-e5-base FP32 ONNX graph",
    "int8_receipt": args.int8_prefix + ".json",
    "fp32_receipt": args.fp32_prefix + ".json",
    "int8_final_batch_size": int8_receipt["runs"][-1]["batch_size"],
    "fp32_final_batch_size": fp32_receipt["runs"][-1]["batch_size"],
    "sample_sha256": int8_receipt["sample"]["sample_sha256"],
    "vector_files_sha256": {
        pathlib.Path(prefix + suffix).name: hashlib.sha256(
            (root / (prefix + suffix)).read_bytes()
        ).hexdigest()
        for prefix in [args.int8_prefix, args.fp32_prefix]
        for suffix in ["-sample-vectors.npy", "-query-vectors.npy"]
    },
    "passages_cosine_same_text": cosine_report(int8, fp32),
    "queries_cosine_same_text": cosine_report(query_int8, query_fp32),
    "three_query_top10_set_overlap_against_same_small_sample": overlaps,
    "top10_metric_definition": "cardinality(intersection(INT8 top-k, FP32 top-k)) / k; k=min(10, number of passages)",
    "limitations": ["Numerical agreement, not labeled Polish legal retrieval accuracy.",
                    "Agreement applies only to the CPU, runtime and batch settings recorded in the two input receipts.",
                    "Dynamic quantization can be batch-dependent; verify the batch sizes in both named receipts.",
                    "Only a small random NSA passage sample and three illustrative queries."]}
(root / args.out).write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
