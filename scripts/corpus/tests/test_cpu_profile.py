"""CPU profile identity, source coverage and bounded inference contracts."""

import copy
import hashlib
import importlib
import io
import itertools
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from scripts.corpus import core


MODEL = "intfloat/multilingual-e5-base"


class CharacterTokenizer:
    """Predictable token boundaries including two special tokens."""

    def encode(self, text):
        return SimpleNamespace(ids=[0, *[ord(c) + 10 for c in text], 2])


def tokenizer_fixture(directory, cfg):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    vocab = {"<unk>": 0, "<pad>": 1, "<s>": 2, "</s>": 3}
    for character in " abcdefghijklmnopqrstuvwxyz:żółw😀":
        if character not in vocab:
            vocab[character] = len(vocab)
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 2), ("</s>", 3)]
    )
    tokenizer.enable_truncation(max_length=7)
    tokenizer.enable_padding(length=16, pad_id=1, pad_token="<pad>")
    path = Path(directory) / cfg["tokenizer_file"]
    tokenizer.save(str(path))
    return dict(cfg, tokenizer_sha256=core.sha(path))


class ProcessFixtureEncoder:
    """An actual spawned worker with controlled timings, without a model."""

    def __init__(self, cfg, model_dir, *, cpu_set=None):
        self.path = Path(model_dir) / f"worker-{os.getpid()}.jsonl"
        self.record({"event": "init", "pid": os.getpid(),
                     "cpus": sorted(os.sched_getaffinity(0)),
                     "blas": os.environ.get("OPENBLAS_NUM_THREADS"),
                     "omp": os.environ.get("OMP_NUM_THREADS")})

    def record(self, value):
        with self.path.open("a") as out:
            out.write(json.dumps(value) + "\n")

    def embed_one(self, text, task="document"):
        index, delay = text.split(":")
        index = int(index)
        self.record({"event": "encode", "index": index, "task": task})
        time.sleep(float(delay))
        vector = [0.0] * 768
        vector[index] = 1.0
        return vector, index + 10


class CpuProfileTests(unittest.TestCase):
    def setUp(self):
        self.affinity = os.sched_getaffinity(0)
        self.thread_env = {key: os.environ.get(key) for key in (
            "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}

    def tearDown(self):
        os.sched_setaffinity(0, self.affinity)
        for key, value in self.thread_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def cpu(self):
        try:
            return core.configuration(MODEL)
        except ValueError as exc:
            self.fail(f"The CPU profile must be an explicit supported profile: {exc}")

    def test_vertex_hashes_remain_byte_for_byte_and_cpu_identity_is_distinct(self):
        expected = {
            "text-multilingual-embedding-002": "77517eafbcb3711f75ac17235fe4d76e7d8180e468845834f7e95b9ec54cbe51",
            "gemini-embedding-001": "4430d16aca117334bd980d02bfca08f8cbf59a03eb8af73f415ab23154280f06",
        }
        for model, checksum in expected.items():
            self.assertEqual(core.digest(core.configuration(model)), checksum)
        cfg = self.cpu()
        self.assertNotIn(core.digest(cfg), expected.values())
        self.assertEqual((cfg["provider"], cfg["profile"], cfg["dimensions"]),
                         ("onnxruntime", "e5-base-768-onnx-int8-v1", 768))
        self.assertEqual(cfg["checkpoint_chunks"], 4096)
        for key in ["model_sha256", "tokenizer_sha256", "document_prefix", "query_prefix", "batch_size", "chunker"]:
            changed = copy.deepcopy(cfg)
            changed[key] = str(changed[key]) + "-changed"
            self.assertNotEqual(core.digest(cfg), core.digest(changed), key)

    def test_cpu_windows_preserve_all_original_utf8_bytes_and_exact_token_limit(self):
        cfg = self.cpu()
        tokenizer = CharacterTokenizer()
        text = "żółw😀abcdefghijklmnopqrstuv" * 120
        source = text.encode("utf-8")
        with patch("scripts.corpus.cpu_e5.load_tokenizer", return_value=tokenizer):
            spans = list(core.profile_windows(text, cfg))
        self.assertGreater(len(spans), len(list(core.windows(text))))
        self.assertEqual((spans[0][0], spans[-1][1]), (0, len(source)))
        for left, right, content in spans:
            self.assertEqual(source[left:right].decode("utf-8"), content)
            self.assertLessEqual(right - left, cfg["window_bytes"])
            self.assertLessEqual(len(tokenizer.encode(cfg["document_prefix"] + content).ids), 512)
        for before, after in itertools.pairwise(spans):
            self.assertLess(before[0], after[0])
            self.assertLessEqual(after[0], before[1])
            self.assertIn(before[1] - after[0], range(157, 161))
        with patch("scripts.corpus.cpu_e5.load_tokenizer", side_effect=AssertionError("must not load")):
            self.assertEqual(list(core.profile_windows("", cfg)), [])
            for bad in [None, 0, " \n\t", "text\x00tail"]:
                with self.assertRaises(ValueError):
                    list(core.profile_windows(bad, cfg))

    def test_prepare_and_map_reconstruct_the_same_cpu_offsets_and_uuid(self):
        cfg = self.cpu()
        import pyarrow as pa
        import pyarrow.parquet as pq
        from scripts.corpus import mapping, prepare

        text = "ż😀 prawomocny wyrok " * 200
        doc_id = uuid.uuid4()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "documents.parquet"
            pq.write_table(pa.Table.from_pylist([
                {"id": str(doc_id), "full_text": text},
                {"id": str(uuid.uuid4()), "full_text": ""},
            ]), path)
            with patch("scripts.corpus.cpu_e5.load_tokenizer", return_value=CharacterTokenizer()):
                counted = prepare.count(text, cfg)
                rows = list(mapping.input_rows(path, cfg))
                spans = list(core.profile_windows(text, cfg))
            self.assertEqual(counted["chunks"], len(rows))
            self.assertEqual(counted["text_bytes"], len(text.encode("utf-8")))
            for index, (row, (left, right, content)) in enumerate(zip(rows, spans)):
                self.assertEqual((row["byte_start"], row["byte_end"], row["chunk_text"]), (left, right, content))
                self.assertEqual(row["id"], str(uuid.uuid5(doc_id, f"{cfg['chunker']}:{index}:{left}:{right}")))

    def test_vertex_dispatch_does_not_load_cpu_runtime(self):
        self.cpu()
        text = "ab😀cdefż" * 1000
        with patch("scripts.corpus.cpu_e5.load_tokenizer", side_effect=AssertionError("CPU path touched")):
            self.assertEqual(list(core.profile_windows(text, core.configuration())), list(core.windows(text)))

    def test_tokenizer_is_verified_once_and_disables_embedded_truncation_and_padding(self):
        cfg = self.cpu()
        from scripts.corpus import cpu_e5

        with tempfile.TemporaryDirectory() as tmp:
            cfg = tokenizer_fixture(tmp, cfg)
            tokenizer = cpu_e5.load_tokenizer(cfg, Path(tmp))
            self.assertEqual(len(tokenizer.encode("abc").ids), 5)
            self.assertEqual(len(tokenizer.encode("a" * 600).ids), 602)
            # The verified in-memory tokenizer is reused; fragment iteration does
            # not repeatedly hash/read a large tokenizer file.
            (Path(tmp) / cfg["tokenizer_file"]).write_bytes(b"corrupt after loading")
            self.assertIs(cpu_e5.load_tokenizer(cfg, Path(tmp)), tokenizer)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tokenizer_fixture(tmp, cfg)
            (Path(tmp) / cfg["tokenizer_file"]).write_bytes(b"corrupt before loading")
            with self.assertRaisesRegex(ValueError, "checksum|SHA"):
                cpu_e5.load_tokenizer(cfg, Path(tmp))

    def test_missing_tokenizer_does_not_implicitly_use_network(self):
        cfg = self.cpu()
        from scripts.corpus import cpu_e5

        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", side_effect=AssertionError("network")):
            with self.assertRaises(FileNotFoundError):
                cpu_e5.load_tokenizer(cfg, Path(tmp))

    def test_downloads_verify_sha_before_publish_and_tokenizer_only_skips_model(self):
        cfg = self.cpu()
        from scripts.corpus import cpu_e5

        tokenizer_bytes, model_bytes = b"fixture tokenizer", b"fixture graph"
        cfg = dict(cfg, tokenizer_sha256=hashlib.sha256(tokenizer_bytes).hexdigest(),
                   model_sha256=hashlib.sha256(model_bytes).hexdigest())
        urls = []

        def response(url, **kwargs):
            value = url.full_url if hasattr(url, "full_url") else url
            urls.append(value)
            return io.BytesIO(tokenizer_bytes if value.endswith("tokenizer.json") else model_bytes)

        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", side_effect=response):
            assets = cpu_e5.download_assets(cfg, Path(tmp), tokenizer_only=True)
            self.assertEqual(set(assets), {"tokenizer"})
            self.assertEqual((Path(tmp) / cfg["tokenizer_file"]).read_bytes(), tokenizer_bytes)
            self.assertFalse((Path(tmp) / cfg["model_file"]).exists())
            assets = cpu_e5.download_assets(cfg, Path(tmp), tokenizer_only=False)
            self.assertEqual(set(assets), {"tokenizer", "model"})
            self.assertEqual((Path(tmp) / cfg["model_file"]).read_bytes(), model_bytes)
        self.assertEqual(urls[0], f"https://huggingface.co/{MODEL}/resolve/{cfg['model_revision']}/tokenizer.json")
        self.assertEqual(urls[1], cfg.get("model_download_url") or
                         f"https://huggingface.co/{MODEL}/resolve/{cfg['model_revision']}/{cfg['model_file']}")
        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", return_value=io.BytesIO(b"wrong bytes")):
            with self.assertRaisesRegex(ValueError, "checksum|SHA"):
                cpu_e5.download_assets(cfg, Path(tmp), tokenizer_only=True)
            self.assertFalse((Path(tmp) / cfg["tokenizer_file"]).exists())
            self.assertFalse(any(path.is_file() for path in Path(tmp).rglob("*")))

    def test_import_and_configuration_do_not_load_numpy_or_onnx(self):
        result = subprocess.run([sys.executable, "-c", "import sys; from scripts.corpus import core, cpu_e5; core.configuration('intfloat/multilingual-e5-base'); assert 'numpy' not in sys.modules; assert 'onnxruntime' not in sys.modules"],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_derived_graph_uses_release_but_keeps_pinned_hf_tokenizer_and_sha(self):
        from scripts.corpus import cpu_e5

        graph, tokenizer = b"derived graph", b"pinned tokenizer"
        url = "https://github.com/elconcept/juddges-compute/releases/download/model-v1/model_quint8_u8u8.onnx"
        cfg = dict(self.cpu(), model_file="onnx/model_quint8_u8u8.onnx",
                   model_download_url=url, model_sha256=hashlib.sha256(graph).hexdigest(),
                   tokenizer_sha256=hashlib.sha256(tokenizer).hexdigest())
        seen = []

        def response(source, **_kwargs):
            seen.append(source)
            return io.BytesIO(graph if source == url else tokenizer)

        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", side_effect=response):
            assets = cpu_e5.download_assets(cfg, Path(tmp), tokenizer_only=False)
            self.assertEqual((Path(tmp) / cfg["model_file"]).read_bytes(), graph)
            self.assertEqual(assets["model"]["sha256"], cfg["model_sha256"])
            self.assertEqual(seen, [
                f"https://huggingface.co/{MODEL}/resolve/{cfg['model_revision']}/tokenizer.json", url])
        with tempfile.TemporaryDirectory() as tmp, patch("urllib.request.urlopen", return_value=io.BytesIO(b"replaced graph")):
            token_path = Path(tmp) / cfg["tokenizer_file"]
            token_path.write_bytes(tokenizer)
            with self.assertRaisesRegex(ValueError, "checksum"):
                cpu_e5.download_assets(cfg, Path(tmp), tokenizer_only=False)
            self.assertFalse((Path(tmp) / cfg["model_file"]).exists())
        for invalid in [url.replace("https:", "http:"), url + "?token=example",
                        url.replace("github.com/", "github.com.evil.example/"),
                        url.replace("model_quint8_u8u8.onnx", "other.onnx")]:
            with self.assertRaisesRegex(ValueError, "Release"):
                cpu_e5._source_url(dict(cfg, model_download_url=invalid), "model")

    def test_encoder_uses_mask_pad_prefixes_float32_then_fp16_and_rejects_bad_outputs(self):
        cfg = self.cpu()
        from scripts.corpus import cpu_e5
        self.assertTrue(hasattr(cpu_e5, "E5Encoder"), "CPU encoder is not implemented")
        import numpy as np

        encoded, feeds = [], []
        mode = {"kind": "valid"}

        class MaskedTokenizer:
            def encode(self, text):
                encoded.append(text)
                return SimpleNamespace(ids=[5, 6, 999], attention_mask=[1, 1, 0])

        class Options:
            def add_session_config_entry(self, key, value):
                self.spinning = (key, value)

        class Session:
            def __init__(self, path, sess_options, providers):
                self.options = sess_options
                self.providers = providers

            def get_inputs(self):
                return [SimpleNamespace(name=name) for name in ("input_ids", "attention_mask", "token_type_ids")]

            def get_outputs(self):
                return [SimpleNamespace(name="last_hidden_state")]

            def get_providers(self):
                return self.providers

            def run(self, names, feed):
                feeds.append(feed)
                width = 767 if mode["kind"] == "dimension" else 768
                hidden = np.zeros((1, 3, width), dtype=np.float32)
                if mode["kind"] != "zero":
                    hidden[0, :2, 0], hidden[0, :2, 1] = 3, 4
                    hidden[0, 2, :] = 9999  # Padding must not affect mean pooling.
                if mode["kind"] == "nan":
                    hidden[0, 0, 0] = np.nan
                return [hidden]

        ort = SimpleNamespace(__version__=cfg["onnxruntime_version"], SessionOptions=Options,
                              ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0),
                              GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL=99), InferenceSession=Session)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = tokenizer_fixture(tmp, dict(cfg, numpy_version=np.__version__))
            path = Path(tmp) / cfg["model_file"]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"controlled ONNX fixture")
            cfg["model_sha256"] = core.sha(path)
            with patch.dict(sys.modules, {"onnxruntime": ort}), patch("scripts.corpus.cpu_e5.load_tokenizer", return_value=MaskedTokenizer()):
                encoder = cpu_e5.E5Encoder(cfg, Path(tmp), cpu_set=tuple(sorted(self.affinity)[:2]))
                vector, tokens = encoder.embed_one("pytanie", task="query")
                self.assertEqual((vector.shape, vector.dtype, tokens), ((768,), np.dtype("float32"), 2))
                np.testing.assert_array_equal(vector[:2], np.asarray([.6, .8], dtype=np.float32))
                self.assertEqual(feeds[0]["input_ids"].tolist(), [[5, 6, 1]])
                self.assertEqual(feeds[0]["attention_mask"].tolist(), [[1, 1, 0]])
                self.assertEqual(feeds[0]["token_type_ids"].tolist(), [[0, 0, 0]])
                encoder.embed_one("wyrok", task="document")
                # Valid source documents can contain a window consisting only
                # of whitespace; its original bytes must still be represented.
                encoder.embed_one(" \n\t", task="document")
                self.assertEqual(encoded, ["query: pytanie", "passage: wyrok", "passage:  \n\t"])
                with self.assertRaises(ValueError):
                    encoder.embed_one(" \n\t", task="query")
                blob = cpu_e5._fp16(vector)
                self.assertEqual(len(blob), 1536)
                norm = sum(x*x for x in struct.unpack("<768e", blob)) ** .5
                self.assertAlmostEqual(norm, 1, delta=.002)
                self.assertEqual((encoder.session.options.intra_op_num_threads,
                                  encoder.session.options.inter_op_num_threads), (2, 1))
                for bad in ["dimension", "nan", "zero"]:
                    mode["kind"] = bad
                    with self.assertRaises(ValueError):
                        encoder.embed_one("wyrok", task="document")
                with self.assertRaises(ValueError):
                    encoder.embed_one("wyrok", task="wrong-role")
                if len(self.affinity) >= 4:
                    # The corpus can use one 4-CPU session while remote query
                    # keeps its default 2-CPU session and identical numerics.
                    mode["kind"] = "valid"
                    os.sched_setaffinity(0, self.affinity)
                    four = tuple(sorted(self.affinity)[:4])
                    encoder4 = cpu_e5.E5Encoder(cfg, Path(tmp), cpu_set=four)
                    result4, _ = encoder4.embed_one("wyrok", task="document")
                    np.testing.assert_array_equal(result4, vector)
                    self.assertEqual(os.sched_getaffinity(0), set(four))
                    self.assertEqual(encoder4.session.options.intra_op_num_threads, 4)
                    self.assertEqual(encoder4.session.options.inter_op_num_threads, 1)
                    self.assertEqual(os.environ["OMP_NUM_THREADS"], "4")
            # A real fixture tokenizer proves >512 includes prefix and specials
            # and is rejected before the controlled ONNX session is invoked.
            mode["kind"] = "valid"
            with patch.dict(sys.modules, {"onnxruntime": ort}):
                encoder = cpu_e5.E5Encoder(cfg, Path(tmp), cpu_set=tuple(sorted(self.affinity)[:2]))
                before = len(feeds)
                with self.assertRaisesRegex(ValueError, "token"):
                    encoder.embed_one("a" * 510, task="query")
                self.assertEqual(len(feeds), before)
                with self.assertRaisesRegex(ValueError, "version"):
                    cpu_e5.E5Encoder(dict(cfg, numpy_version="invalid"), Path(tmp))
                path.write_bytes(b"corrupt graph")
                with self.assertRaisesRegex(ValueError, "checksum"):
                    cpu_e5.E5Encoder(cfg, Path(tmp))

    def test_spawn_pool_has_two_disjoint_workers_and_preserves_input_order(self):
        cfg = self.cpu()
        from scripts.corpus import cpu_e5
        self.assertTrue(hasattr(cpu_e5, "CpuPool"), "CPU pool is not implemented")
        if len(self.affinity) < 4:
            self.skipTest("four allowed CPUs are required for the spawn fixture")
        allowed = sorted(self.affinity)
        cpu_sets = (tuple(allowed[:2]), tuple(allowed[2:4]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(cpu_e5, "E5Encoder", ProcessFixtureEncoder):
            with cpu_e5.CpuPool(cfg, Path(tmp), cpu_sets) as pool:
                result = list(pool.encode_passages(["0:0.15", "1:0", "2:0", "3:0"]))
                again = list(pool.encode_passages(["4:0"]))
                self.assertEqual(os.sched_getaffinity(0), self.affinity)
            self.assertEqual([tokens for _, tokens in result + again], [10, 11, 12, 13, 14])
            for index, (blob, _) in enumerate(result + again):
                values = struct.unpack("<768e", blob)
                self.assertEqual(values[index], 1)
                self.assertEqual(sum(values), 1)
            events = [json.loads(line) for path in Path(tmp).glob("worker-*.jsonl") for line in path.read_text().splitlines()]
            initializations = [event for event in events if event["event"] == "init"]
            self.assertEqual(len(initializations), 2)
            self.assertEqual({tuple(x["cpus"]) for x in initializations}, set(cpu_sets))
            self.assertNotIn(os.getpid(), [x["pid"] for x in initializations])
            self.assertTrue(all(x["blas"] == "1" for x in initializations))
            self.assertTrue(all(x["omp"] == "2" for x in initializations))

    def test_single_four_cpu_worker_preserves_order_reuse_and_deadline_prefix(self):
        cfg = self.cpu()
        from scripts.corpus import cpu_e5
        if len(self.affinity) < 4:
            self.skipTest("four allowed CPUs are required for the spawn fixture")
        four = tuple(sorted(self.affinity)[:4])
        with tempfile.TemporaryDirectory() as tmp, patch.object(cpu_e5, "E5Encoder", ProcessFixtureEncoder):
            with cpu_e5.CpuPool(cfg, Path(tmp), (four,)) as pool:
                result = list(pool.encode_passages(["0:0.02", "1:0", "2:0"]))
                prefix = list(pool.encode_passages(["3:0.15", "4:0"], admit_until=time.monotonic()+.05))
                self.assertEqual([tokens for _, tokens in prefix], [13])
                events = [json.loads(line) for path in Path(tmp).glob("worker-*.jsonl") for line in path.read_text().splitlines()]
                self.assertEqual([x["index"] for x in events if x["event"] == "encode"], [0, 1, 2, 3])
                resumed = list(pool.encode_passages(["4:0"]))
                self.assertEqual(os.sched_getaffinity(0), self.affinity)
            self.assertEqual([tokens for _, tokens in result + prefix + resumed], [10, 11, 12, 13, 14])
            for index, (blob, _) in enumerate(result + prefix + resumed):
                values = struct.unpack("<768e", blob)
                self.assertEqual(values[index], 1)
                self.assertEqual(sum(values), 1)
            events = [json.loads(line) for path in Path(tmp).glob("worker-*.jsonl") for line in path.read_text().splitlines()]
            initializations = [event for event in events if event["event"] == "init"]
            self.assertEqual(len(initializations), 1)
            self.assertEqual(initializations[0]["cpus"], list(four))
            self.assertEqual(initializations[0]["omp"], "4")
            self.assertEqual(initializations[0]["blas"], "1")
            self.assertNotEqual(initializations[0]["pid"], os.getpid())

    def test_pool_rejects_topologies_other_than_one_by_four_or_two_by_two(self):
        cfg = self.cpu()
        from scripts.corpus import cpu_e5
        if len(self.affinity) < 4:
            self.skipTest("four allowed CPUs are required for topology cases")
        four = tuple(sorted(self.affinity)[:4])
        for invalid in [(), (four[:2],), (four[:3],), (four, four), (four[:2], four[:2])]:
            with self.subTest(topology=invalid), self.assertRaises(ValueError):
                cpu_e5.CpuPool(cfg, Path("unused-fixture-path"), invalid)

    def test_pool_deadline_stops_admission_and_drains_only_contiguous_prefix(self):
        cfg = self.cpu()
        from scripts.corpus import cpu_e5
        self.assertTrue(hasattr(cpu_e5, "CpuPool"), "CPU pool is not implemented")
        if len(self.affinity) < 4:
            self.skipTest("four allowed CPUs are required for the spawn fixture")
        allowed = sorted(self.affinity)
        cpu_sets = (tuple(allowed[:2]), tuple(allowed[2:4]))
        with tempfile.TemporaryDirectory() as tmp, patch.object(cpu_e5, "E5Encoder", ProcessFixtureEncoder):
            with cpu_e5.CpuPool(cfg, Path(tmp), cpu_sets) as pool:
                self.assertEqual(list(pool.encode_passages(["7:0"], admit_until=time.monotonic()-1)), [])
                self.assertEqual(list(Path(tmp).iterdir()), [])
                list(pool.encode_passages(["0:0"]))  # Warm the two fixture workers.
                result = list(pool.encode_passages(["1:0.15", "2:0", "3:0"], admit_until=time.monotonic()+.05))
            self.assertEqual([tokens for _, tokens in result], [11, 12])
            events = [json.loads(line) for path in Path(tmp).glob("worker-*.jsonl") for line in path.read_text().splitlines()]
            self.assertEqual(sorted(x["index"] for x in events if x["event"] == "encode"), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
