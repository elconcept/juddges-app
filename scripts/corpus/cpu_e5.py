"""Pinned E5 CPU assets and token-safe windows; no ML runtime at import time."""

import importlib.metadata
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
import os
from pathlib import Path
import re
import struct
import tempfile
import time
import urllib.request
from urllib.parse import urlsplit

from .core import sha

MODEL = "intfloat/multilingual-e5-base"
PROFILE = "e5-base-768-onnx-int8-v1"
TOKENIZER_CACHE = {}
THREAD_ENV = {
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
_ENCODER = None


def _require_cpu(cfg):
    if (cfg.get("provider"), cfg.get("model"), cfg.get("profile"), cfg.get("chunker")) != (
        "onnxruntime", MODEL, PROFILE, "utf8-e5-token-bounded-v1"
    ):
        raise ValueError("unsupported CPU embedding profile")
    if (cfg.get("dimensions"), cfg.get("batch_size"), cfg.get("max_tokens"), cfg.get("pad_token_id")) != (768, 1, 512, 1):
        raise ValueError("invalid CPU dimensions, batch size or token contract")


def _model_dir(model_dir=None):
    if model_dir is not None:
        return Path(model_dir).resolve()
    value = os.environ.get("CORPUS_CPU_MODEL_DIR")
    if value:
        return Path(value).resolve()
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return (cache / "juddges-corpus" / PROFILE).resolve()


def _asset(cfg, model_dir, kind):
    name, checksum = cfg[f"{kind}_file"], cfg[f"{kind}_sha256"]
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError("invalid CPU asset path")
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("invalid CPU asset SHA256")
    path = model_dir / relative
    if not path.resolve().is_relative_to(model_dir.resolve()):
        raise ValueError("CPU asset escapes model directory")
    return path, checksum


def _verified(path, checksum):
    if not path.is_file():
        raise FileNotFoundError(f"CPU asset missing; run download_assets first: {path}")
    if sha(path) != checksum:
        raise ValueError(f"CPU asset checksum mismatch: {path.name}")
    return path


def _source_url(cfg, kind):
    if kind == "model" and "model_download_url" in cfg:
        value = cfg["model_download_url"]
        parsed = urlsplit(value)
        expected = r"/elconcept/juddges-compute/releases/download/[A-Za-z0-9][A-Za-z0-9._-]*/" + re.escape(Path(cfg["model_file"]).name)
        if (parsed.scheme != "https" or parsed.netloc != "github.com"
                or parsed.query or parsed.fragment or not re.fullmatch(expected, parsed.path)):
            raise ValueError("derived CPU model must use the pinned public Release asset URL")
        return value
    return f"https://huggingface.co/{MODEL}/resolve/{cfg['model_revision']}/{cfg[f'{kind}_file']}"


def download_assets(cfg, model_dir, *, tokenizer_only):
    """Publish only SHA-verified pinned public assets, using temp+rename."""
    _require_cpu(cfg)
    if not re.fullmatch(r"[0-9a-f]{40}", cfg["model_revision"]):
        raise ValueError("CPU model revision must be an immutable commit")
    directory = _model_dir(model_dir)
    assets = {}
    for kind in ("tokenizer",) if tokenizer_only else ("tokenizer", "model"):
        path, checksum = _asset(cfg, directory, kind)
        url = _source_url(cfg, kind)
        if not path.is_file() or sha(path) != checksum:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = None
            try:
                with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False) as out:
                    temp = Path(out.name)
                    with urllib.request.urlopen(url, timeout=60) as response:
                        while block := response.read(1024 * 1024):
                            out.write(block)
                    out.flush()
                    os.fsync(out.fileno())
                _verified(temp, checksum)
                temp.replace(path)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
        assets[kind] = {"path": str(path), "sha256": checksum, "bytes": path.stat().st_size, "url": url}
    return assets


def load_tokenizer(cfg, model_dir=None):
    """Load a verified tokenizer once per process; never download or import ORT."""
    _require_cpu(cfg)
    directory = _model_dir(model_dir)
    path, checksum = _asset(cfg, directory, "tokenizer")
    key = (os.getpid(), str(path), checksum, cfg["tokenizers_version"])
    if key not in TOKENIZER_CACHE:
        _verified(path, checksum)
        if importlib.metadata.version("tokenizers") != cfg["tokenizers_version"]:
            raise ValueError("tokenizers runtime version differs from CPU profile")
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(path))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        if tokenizer.token_to_id("<pad>") != cfg["pad_token_id"]:
            raise ValueError("tokenizer padding ID differs from CPU profile")
        TOKENIZER_CACHE[key] = tokenizer
    return TOKENIZER_CACHE[key]


def token_windows(text, cfg):
    """Original UTF-8 byte ranges, including prefix/specials in the token cap."""
    _require_cpu(cfg)
    if not isinstance(text, str) or (text and not text.strip()) or "\x00" in text:
        raise ValueError("empty/invalid PostgreSQL text")
    size, overlap = cfg["window_bytes"], cfg["overlap_bytes"]
    if size < 4 or not 0 <= overlap <= size - 4:
        raise ValueError("invalid byte window")
    if not text:
        return
    tokenizer = load_tokenizer(cfg)
    prefix, limit = cfg["document_prefix"], cfg["max_tokens"]
    data = text.encode("utf-8")
    start = 0
    while start < len(data):
        end = min(start + size, len(data))
        while end < len(data) and data[end] & 0xC0 == 0x80:
            end -= 1
        content = data[start:end].decode("utf-8")
        if len(tokenizer.encode(prefix + content).ids) > limit:
            low, high, safe = 1, len(content), 0
            while low <= high:
                middle = (low + high) // 2
                if len(tokenizer.encode(prefix + content[:middle]).ids) <= limit:
                    safe, low = middle, middle + 1
                else:
                    high = middle - 1
            if not safe:
                raise ValueError("no nonempty CPU chunk fits the token limit")
            content = content[:safe]
            end = start + len(content.encode("utf-8"))
        if len(tokenizer.encode(prefix + content).ids) > limit:
            raise ValueError("CPU chunk exceeds token limit after boundary adjustment")
        yield start, end, content
        if end == len(data):
            break
        start = max(start + 1, end - overlap)
        while data[start] & 0xC0 == 0x80:
            start += 1


def _cpu_set(cpus):
    cpus = tuple(cpus)
    if (len(cpus) not in (2, 4) or len(set(cpus)) != len(cpus)
            or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
            or not set(cpus).issubset(os.sched_getaffinity(0))):
        raise ValueError("encoder requires two or four distinct allowed CPUs")
    return cpus


def _pin(cpus):
    cpus = _cpu_set(cpus)
    os.sched_setaffinity(0, cpus)
    os.environ.update(THREAD_ENV, OMP_NUM_THREADS=str(len(cpus)))
    return cpus


class E5Encoder:
    """One fixed batch-1 encoder, shared by document workers and remote queries.

    Construction pins this process before importing the ML runtime. Call it in a
    dedicated worker; no model, tokenizer or network operation happens at import.
    Hardware qualification is an external pilot gate, not inferred from a CPU
    flag or from the VNNI artifact's filename.
    """

    def __init__(self, cfg, model_dir=None, *, cpu_set=None):
        _require_cpu(cfg)
        cpus = _pin(sorted(os.sched_getaffinity(0))[:2] if cpu_set is None else cpu_set)
        import numpy as np
        import onnxruntime as ort

        if np.__version__ != cfg["numpy_version"] or ort.__version__ != cfg["onnxruntime_version"]:
            raise ValueError("inference runtime version differs from CPU profile")
        if (cfg["pooling"], cfg["normalization"]) != (
            "attention-mask-mean-f64", "L2-f64-then-f32-then-f16le"
        ):
            raise ValueError("unsupported CPU pooling or normalization")
        directory = _model_dir(model_dir)
        path, checksum = _asset(cfg, directory, "model")
        _verified(path, checksum)
        self.cfg, self.np = dict(cfg), np
        self.tokenizer = load_tokenizer(cfg, directory)
        options = ort.SessionOptions()
        options.intra_op_num_threads = len(cpus)
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.inputs = {value.name for value in self.session.get_inputs()}
        if self.inputs not in (
            {"input_ids", "attention_mask"}, {"input_ids", "attention_mask", "token_type_ids"}
        ) or [value.name for value in self.session.get_outputs()] != ["last_hidden_state"]:
            raise ValueError("unsupported CPU model input/output contract")
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise ValueError("CPU encoder must use only CPUExecutionProvider")

    def embed_one(self, text, task="query"):
        """Return normalized float32[768] and exact tokens, without truncation."""
        if task not in ("query", "document"):
            raise ValueError("CPU embedding task must be query or document")
        if (not isinstance(text, str) or not text or "\x00" in text
                or (task == "query" and not text.strip())):
            raise ValueError("empty/invalid embedding text")
        np = self.np
        encoding = self.tokenizer.encode(self.cfg[f"{task}_prefix"] + text)
        length = len(encoding.ids)
        if not 0 < length <= self.cfg["max_tokens"]:
            raise ValueError("CPU input exceeds token limit; re-chunk instead of truncating")
        attention = getattr(encoding, "attention_mask", [1] * length)
        if (len(attention) != length or any(value not in (0, 1) for value in attention)
                or not any(attention)):
            raise ValueError("invalid CPU tokenizer attention mask")
        mask = np.asarray([attention], dtype=np.int64)
        ids = np.asarray([encoding.ids], dtype=np.int64)
        ids[mask == 0] = self.cfg["pad_token_id"]
        feed = {"input_ids": ids, "attention_mask": mask}
        if "token_type_ids" in self.inputs:
            feed["token_type_ids"] = np.zeros_like(ids)
        hidden = self.session.run(["last_hidden_state"], feed)[0]
        if hidden.shape != (1, length, 768) or not np.isfinite(hidden).all():
            raise ValueError("CPU model returned invalid dimensions or non-finite values")
        token_count = int(mask.sum())
        pooled = (hidden.astype(np.float64) * mask[:, :, None]).sum(axis=1) / token_count
        norm = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(norm).all() or not (norm > 0).all():
            raise ValueError("CPU model returned a zero or invalid vector norm")
        vector = (pooled / norm).astype(np.float32)[0]
        return vector, token_count


def _fp16(vector):
    """The only corpus-codec step; query consumers retain the float32 vector."""
    values = tuple(float(value) for value in vector)
    if (len(values) != 768 or not all(math.isfinite(value) for value in values)
            or abs(math.sqrt(sum(value * value for value in values)) - 1) > .002):
        raise ValueError("invalid normalized CPU vector")
    encoded = struct.pack("<768e", *values)
    rounded = struct.unpack("<768e", encoded)
    if abs(math.sqrt(sum(value * value for value in rounded)) - 1) > .002:
        raise ValueError("CPU vector norm outside FP16 loader tolerance")
    return encoded


def _worker_init(cfg, model_dir, cpus, encoder_class):
    global _ENCODER
    _pin(cpus)
    _ENCODER = encoder_class(cfg, model_dir, cpu_set=cpus)


def _worker_ready():
    return os.getpid()


def _worker_encode(text):
    vector, tokens = _ENCODER.embed_one(text, task="document")
    if type(tokens) is not int or not 0 < tokens <= 512:
        raise ValueError("invalid CPU token count")
    return _fp16(vector), tokens


class CpuPool:
    """Lazy 1x4 or 2x2 CPU pool; one ordered in-flight text per worker."""

    def __init__(self, cfg, model_dir, cpu_sets):
        _require_cpu(cfg)
        self.cpu_sets = tuple(_cpu_set(cpus) for cpus in cpu_sets)
        if (tuple(map(len, self.cpu_sets)) not in ((4,), (2, 2))
                or len({cpu for cpus in self.cpu_sets for cpu in cpus}) != 4):
            raise ValueError("CPU pool requires one four-CPU worker or two disjoint two-CPU workers")
        self.cfg, self.model_dir = dict(cfg), _model_dir(model_dir)
        self.executors = []
        self.closed = self.busy = False

    def __enter__(self):
        if self.closed:
            raise RuntimeError("CPU pool is closed")
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        self.closed = True
        for executor in self.executors:
            executor.shutdown(wait=True, cancel_futures=True)
        self.executors.clear()

    def _start(self):
        if self.executors:
            return
        context = multiprocessing.get_context("spawn")
        ready = []
        try:
            for cpus in self.cpu_sets:
                affinity = os.sched_getaffinity(0)
                environment = {key: os.environ.get(key) for key in THREAD_ENV}
                try:
                    # Spawn reimports __main__ before the initializer. Inherit
                    # affinity/env at process creation, so even transitive NumPy
                    # imports from a CLI entrypoint already see the right limits.
                    _pin(cpus)
                    executor = ProcessPoolExecutor(
                        max_workers=1, mp_context=context, initializer=_worker_init,
                        initargs=(self.cfg, str(self.model_dir), cpus, E5Encoder),
                    )
                    self.executors.append(executor)
                    ready.append(executor.submit(_worker_ready))
                finally:
                    os.sched_setaffinity(0, affinity)
                    for key, value in environment.items():
                        if value is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = value
            for future in ready:
                future.result()
        except BaseException:
            self.close()
            raise

    def encode_passages(self, texts, *, admit_until=None):
        """Drain admitted work after a monotonic deadline; return only a prefix."""
        if self.closed or self.busy:
            raise RuntimeError("CPU pool is closed or already encoding")
        if admit_until is not None and not math.isfinite(admit_until):
            raise ValueError("CPU admission deadline must be finite monotonic time")
        expired = lambda: admit_until is not None and time.monotonic() >= admit_until
        if expired():
            return
        source = iter(texts)
        try:
            first = next(source)
        except StopIteration:
            return
        self.busy = True
        pending = deque()
        try:
            self._start()
            if expired():
                return
            pending.append((0, self.executors[0].submit(_worker_encode, first)))
            if len(self.executors) == 2 and not expired():
                try:
                    pending.append((1, self.executors[1].submit(_worker_encode, next(source))))
                except StopIteration:
                    pass
            while pending:
                worker, future = pending.popleft()
                result = future.result()
                if not expired():
                    try:
                        text = next(source)
                    except StopIteration:
                        pass
                    else:
                        pending.append((worker, self.executors[worker].submit(_worker_encode, text)))
                yield result
        except BaseException:
            # A failed/abandoned iterator cannot leave work behind for another
            # checkpoint. At most two already-admitted tasks need draining.
            self.close()
            raise
        finally:
            self.busy = False
