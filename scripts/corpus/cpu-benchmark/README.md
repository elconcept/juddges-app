# Public CPU embedding pilot

This measures the pinned `intfloat/multilingual-e5-base` ONNX model on a
checksummed public JuDDGES NSA shard. It does not write a production corpus,
call a paid embedding API, or use the NAS.

```bash
python -m pip install -r requirements-cpu-benchmark.txt
python download_inputs.py
python benchmark_e5.py --cpus 2 --samples 256 --batches 1,8,16 --repeat 2 --out benchmark-int8-2cpu.json
python benchmark_e5.py --cpus 4 --reuse-sample --samples 256 --batches 1,8,16 --repeat 2 --out benchmark-int8-4cpu.json
python download_inputs.py --include-fp32
python benchmark_e5.py --cpus 4 --reuse-sample --samples 32 --batches 1 --repeat 1 --out precision-int8-4cpu.json
python benchmark_e5.py --cpus 4 --reuse-sample --samples 32 --batches 1 --repeat 1 --model-file onnx/model.onnx --out precision-fp32-4cpu.json
python compare_outputs.py --int8-prefix precision-int8-4cpu --fp32-prefix precision-fp32-4cpu --out precision-comparison.json
```

The first run measures every existing 1800-byte/160-byte-overlap window in the
pinned 4,392-document shard. Any window above 512 tokens, including the passage
prefix and special tokens, is rebuilt on original Unicode/UTF-8 boundaries.
No truncation is enabled. A deterministic seed selects the timing sample;
subsequent runs verify and reuse its exact bytes.

The manifest pins weights, tokenizer, prefixes, pooling and normalization.
Quantized weights still produce 768-dimensional vectors; `halfvec(768)` is a
separate storage choice. Production queries must use the same pinned encoder
outside the NAS. Vertex vectors cannot be mixed into this space.

The official INT8 artifact targets AVX-512 VNNI. ONNX Runtime can select other
CPU kernels, but speed and numerical error must be measured on each target
hardware family. The reference check uses exactly the same samples and batch
size on INT8 and FP32. Numerical agreement is not a labeled retrieval-quality
benchmark. Dynamic quantization can depend on batch composition, so the
production batch choice must be fixed in the profile.

Receipts distinguish local execution from GitHub Actions, record actual CPU
flags and affinity, runtime versions, sample hashes, timing and peak process
RSS. Affinity is enforced; a 7 GB cgroup memory ceiling is not imposed by this
script. Peak RSS includes previous work in that process. Timing excludes
source download, initial model loading, output compression/upload and queues.

The initial workflow runs one public hosted job with 2 and 4 CPUs sequentially.
A full mapper will use at most 20 jobs, immutable unit receipts and checkpoints
before the six-hour job limit. The current 27.24-million-chunk Vertex census
is only a planning baseline for this tokenizer; full CPU-profile counts must
be measured again.
