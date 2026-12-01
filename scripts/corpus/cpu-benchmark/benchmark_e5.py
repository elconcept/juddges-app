"""Reproducible, CPU-only E5 benchmark on one pinned public JuDDGES shard.

No text truncation, no provider API, no corpus/database writes. Runtime affinity
and two or four ORT threads constrain CPU use without assuming Actions hardware.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import random
import resource
import statistics
import time

ROOT = pathlib.Path(__file__).resolve().parent
ALLOWED_CPUS = sorted(os.sched_getaffinity(0))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while data := f.read(1024 * 1024):
            h.update(data)
    return h.hexdigest()


def windows(text, tokenizer=None):
    """1800-byte / 160-byte-overlap source windows; optionally token bounded.

    Over-limit candidates shrink on a Unicode character boundary with re-encode
    verification. The next window still overlaps by up to 160 original bytes.
    The binary search guarantees a safe result, not a mathematically maximal one.
    """
    data = text.encode("utf-8")
    start = 0
    while start < len(data):
        end = min(start + 1800, len(data))
        while end < len(data) and data[end] & 0xC0 == 0x80:
            end -= 1
        content = data[start:end].decode("utf-8")
        if tokenizer is not None and len(tokenizer.encode("passage: " + content).ids) > 512:
            low, high, safe = 1, len(content), 0
            while low <= high:
                mid = (low + high) // 2
                if len(tokenizer.encode("passage: " + content[:mid]).ids) <= 512:
                    safe, low = mid, mid + 1
                else:
                    high = mid - 1
            if not safe:
                raise ValueError("Cannot form nonempty safe chunk")
            content = content[:safe]
            end = start + len(content.encode("utf-8"))
            assert len(tokenizer.encode("passage: " + content).ids) <= 512
        yield start, end, content
        if end == len(data):
            break
        start = max(start + 1, end - 160)
        while data[start] & 0xC0 == 0x80:
            start += 1


def prepare_sample(tokenizer, count):
    source = ROOT / "nsa-00045.parquet"
    expected = "ef5a951440841b026d5cd184c0e58bb55e1eabd4868594f04fc32172096cf10d"
    assert sha(source) == expected
    table = pq.read_table(source, columns=["full_text"])
    texts = table.column(0).to_pylist()
    originals = [(doc, start, end, text) for doc, body in enumerate(texts)
                 for start, end, text in windows(body)]
    counts = []
    for offset in range(0, len(originals), 256):
        counts.extend(len(e.ids) for e in tokenizer.encode_batch(
            ["passage: " + r[3] for r in originals[offset:offset+256]]))
    over = {r[0] for r, n in zip(originals, counts) if n > 512}
    adjusted = [r for r in originals if r[0] not in over]
    for doc in sorted(over):
        adjusted.extend((doc, start, end, text) for start, end, text
                        in windows(texts[doc], tokenizer))
    adjusted.sort(key=lambda r: (r[0], r[1]))
    rng = random.Random(20261201)
    sample = rng.sample(adjusted, min(count, len(adjusted)))
    sample_counts = [len(e.ids) for e in tokenizer.encode_batch(["passage: " + r[3] for r in sample])]
    assert max(sample_counts) <= 512
    payload = "".join(json.dumps({"document_row": r[0], "byte_start": r[1],
                                 "byte_end": r[2], "text": r[3]}, ensure_ascii=False,
                                sort_keys=True) + "\n" for r in sample)
    (ROOT / "sample.jsonl").write_text(payload, encoding="utf-8")
    details = {"dataset": "JuDDGES/juddges-pl", "revision": "440826ddcca8e6a8d8999bd4c7711a6f98d270fc",
               "file": "data/nsa-00045.parquet", "source_sha256": expected,
               "documents": len(texts), "source_utf8_bytes": sum(len(s.encode('utf-8')) for s in texts),
               "original_chunks": len(originals), "original_tokens": {
                   "min": min(counts), "p50": float(np.percentile(counts, 50)),
                   "p95": float(np.percentile(counts, 95)), "p99": float(np.percentile(counts, 99)),
                   "max": max(counts), "over_512": sum(n > 512 for n in counts)},
               "documents_requiring_token_aware_chunking": len(over),
               "token_aware_chunks": len(adjusted), "sample_count": len(sample),
               "sample_sha256": hashlib.sha256(payload.encode()).hexdigest(),
               "sample_seed": 20261201, "sample_tokens": {
                   "min": min(sample_counts), "mean": statistics.mean(sample_counts),
                   "p50": float(np.percentile(sample_counts,50)),
                   "p95": float(np.percentile(sample_counts,95)), "max": max(sample_counts)},
               "scope": "One final NSA shard only; not a random sample of all three corpus configurations."}
    (ROOT / "sample-stats.json").write_text(json.dumps(details, indent=2) + "\n")
    print(json.dumps({"sample_stats": details}), flush=True)
    return [r[3] for r in sample], details


def main():
    global np, ort, pq
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpus", type=int, choices=[2, 4], default=2)
    parser.add_argument("--samples", type=int, default=384)
    parser.add_argument("--batches", default="1,8,16")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--model-file", default="onnx/model_qint8_avx512_vnni.onnx")
    parser.add_argument("--out", default="benchmark-int8.json")
    parser.add_argument("--reuse-sample", action="store_true")
    args = parser.parse_args()
    if len(ALLOWED_CPUS) < args.cpus:
        raise ValueError(f"Requested {args.cpus} CPUs but only {len(ALLOWED_CPUS)} are allowed")
    os.sched_setaffinity(0, ALLOWED_CPUS[:args.cpus])
    os.environ.update(OMP_NUM_THREADS=str(args.cpus), OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS=str(args.cpus), TOKENIZERS_PARALLELISM="false")
    import numpy as np
    import onnxruntime as ort
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(ROOT / "model/tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    if args.reuse_sample:
        details = json.loads((ROOT / "sample-stats.json").read_text())
        if sha(ROOT / "sample.jsonl") != details["sample_sha256"]:
            raise ValueError("Stored sample checksum does not match sample-stats.json")
        texts = [json.loads(s)["text"] for s in (ROOT / "sample.jsonl").read_text().splitlines()]
        texts = texts[:args.samples]
    else:
        texts, details = prepare_sample(tok, args.samples)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.cpus
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # Avoid spinning threads while there is no batch to execute.
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    began = time.perf_counter()
    model_path = ROOT / "model" / args.model_file
    sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
    load_seconds = time.perf_counter() - began
    names = {x.name for x in sess.get_inputs()}
    print(json.dumps({"loaded_seconds": load_seconds, "inputs": list(names),
                      "outputs": [x.name for x in sess.get_outputs()]}), flush=True)

    def embed(batch, prefix="passage: "):
        encoded = tok.encode_batch([prefix + s for s in batch])
        length = max(len(x.ids) for x in encoded)
        if length > 512:
            raise ValueError(f"Input of {length} tokens must be re-chunked, never truncated")
        ids = np.full((len(batch), length), 1, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, encoding in enumerate(encoded):
            ids[i, :len(encoding.ids)] = encoding.ids
            mask[i, :len(encoding.ids)] = 1
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in names:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = sess.run(None, feed)[0]
        pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        vectors = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        assert vectors.shape == (len(batch), 768) and np.isfinite(vectors).all()
        return vectors.astype(np.float32)

    results = []
    for batch_size in map(int, args.batches.split(",")):
        embed(texts[:batch_size])
        for repeat in range(args.repeat):
            began = time.perf_counter()
            cpu_began = time.process_time()
            outputs = []
            for offset in range(0, len(texts), batch_size):
                outputs.append(embed(texts[offset:offset+batch_size]))
            elapsed = time.perf_counter() - began
            outputs = np.concatenate(outputs)
            result = {"batch_size": batch_size, "repeat": repeat, "chunks": len(texts),
                      "seconds": elapsed, "process_cpu_seconds": time.process_time() - cpu_began,
                      "chunks_per_second": len(texts)/elapsed,
                      "peak_rss_mib_process_lifetime": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
            results.append(result)
            print(json.dumps(result), flush=True)
            np.save(ROOT / (pathlib.Path(args.out).stem + "-sample-vectors.npy"), outputs)
    queries = ["Kiedy sąd administracyjny może odrzucić skargę z powodu uchybienia terminowi?",
               "Jakie są przesłanki wznowienia postępowania podatkowego?",
               "Czy doręczenie decyzji pełnomocnikowi rozpoczyna bieg terminu do odwołania?"]
    query_latencies = []
    query_vectors = []
    for _ in range(3):
        for q in queries:
            began = time.perf_counter()
            query_vectors.append(embed([q], "query: ")[0])
            query_latencies.append(time.perf_counter() - began)
    np.save(ROOT / (pathlib.Path(args.out).stem + "-query-vectors.npy"), np.asarray(query_vectors))
    github_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    info = {"measured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "environment": "GitHub Actions hosted runner" if github_actions else "Local managed workspace, NOT a GitHub Actions runner",
            "github_actions": github_actions,
            "runner": {k: os.environ.get(k) for k in ["RUNNER_NAME", "RUNNER_OS", "RUNNER_ARCH", "ImageOS", "ImageVersion", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_SHA"]},
            "cpu_model": next(x.split(':',1)[1].strip() for x in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),
            "cpu_flags": next(x.split(':',1)[1].strip() for x in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('flags')),
            "cpu_affinity": sorted(os.sched_getaffinity(0)), "requested_cpus": args.cpus, "intra_op_threads": args.cpus,
            "inter_op_threads": 1, "python": platform.python_version(),
            "packages": {n: importlib.metadata.version(n) for n in ['numpy','onnxruntime','tokenizers','pyarrow','psutil']},
            "model": "intfloat/multilingual-e5-base", "model_revision": "d128750597153bb5987e10b1c3493a34e5a4502a",
            "model_file": args.model_file, "model_sha256": sha(model_path),
            "model_load_seconds": load_seconds, "providers": sess.get_providers(),
            "pooling": "attention-mask mean", "normalization": "L2", "dimensions": 768,
            "passage_prefix": "passage: ", "query_prefix": "query: ", "truncation": False,
            "sample": details, "measured_sample_count": len(texts), "runs": results,
            "query_warm_latency_seconds": {"n": len(query_latencies),
                "median": statistics.median(query_latencies), "p95": float(np.percentile(query_latencies,95))},
            "peak_rss_mib_process_lifetime": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "timing_scope": "Warm model: tokenization, dynamic padding, inference, pooling, L2, float32 validation. Excludes download/model load, source read, checkpoint compression/upload, queue delays.",
            "limits": ["One NSA shard, not full-corpus quality or speed evaluation.",
                       f"Affinity constrains {args.cpus} logical CPUs, but CPU model performance varies across hosts.",
                       "Official qint8_avx512_vnni artifact may have different performance/numerical accuracy on non-VNNI CPU; compare with pinned FP32 reference on each target CPU family.",
                       "Peak RSS observed; no 7GB memory cgroup was imposed.",
                       "No legal retrieval relevance labels were evaluated."]}
    (ROOT / args.out).write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps({"saved": args.out, "query_latency": info['query_warm_latency_seconds'],
                      "peak_rss_mib": info['peak_rss_mib_process_lifetime']}), flush=True)


if __name__ == "__main__":
    main()
