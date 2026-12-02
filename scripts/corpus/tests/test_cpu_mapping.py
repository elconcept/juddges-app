"""CPU Map durability and dispatch contracts; no model inference or network."""

import importlib
import importlib.util
import argparse
import json
import struct
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.corpus import cli, core, prepare, release


CPU_MODEL = "intfloat/multilingual-e5-base"


class SmallTokenizer:
    def encode(self, text):
        return SimpleNamespace(ids=[0, *text.encode(), 2])


def vector(index):
    values = [0.0] * 768
    values[index] = 1.0
    return struct.pack("<768e", *values)


class FixturePool:
    def __init__(self, *, limit=None, forbid=False):
        self.limit, self.forbid = limit, forbid
        self.seen = []

    def encode_passages(self, texts, *, admit_until=None):
        if self.forbid:
            raise AssertionError("already persisted CPU output was inferred again")
        for text in texts[:self.limit]:
            self.seen.append(text)
            yield vector(int(text.rsplit("-", 1)[1])), len(text) + 2


class CpuMappingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = release.LocalStore(self.root / "store")

    def api(self):
        name = "scripts.corpus.cpu_mapping"
        self.assertIsNotNone(importlib.util.find_spec(name), "CPU mapper is not implemented")
        return importlib.import_module(name)

    def prepared(self, texts):
        self.fixture_number = getattr(self, "fixture_number", 0) + 1
        cfg = core.configuration(CPU_MODEL)
        # A small checkpoint makes range/resumption cases cheap and observable.
        cfg["checkpoint_chunks"] = 4
        tokenizer = patch("scripts.corpus.cpu_e5.load_tokenizer", return_value=SmallTokenizer())
        tokenizer.start()
        self.addCleanup(tokenizer.stop)
        source = self.root / "source.parquet"
        pq.write_table(pa.Table.from_pylist([
            {"judgment_id": f"source/{i}", "full_text": text}
            for i, text in enumerate(texts)
        ]), source)
        spec = {
            "dataset": "unified", "dataset_id": "fixture", "config": "pl-nsa",
            "split": "train", "key": f"nsa-fixture-{self.fixture_number}", "revision": "a" * 40,
            "path": source.name, "rows": len(texts), "selection": {},
            "selected_rows": len(texts), "size": source.stat().st_size,
            "lfs_sha256": core.sha(source),
        }
        out = self.root / "prepared"
        report = prepare.prepare(source, spec, cfg, out)
        (unit,) = report["units"]
        descriptor = unit["assets"]["documents"]
        self.store.put(descriptor["tag"], out / descriptor["name"])
        self.store.seal(descriptor["tag"])
        return cfg, unit

    def run_map(self, mapper, cfg, unit, pool, name="map", deadline=None):
        return mapper.map_cpu_unit(
            self.store, cfg, unit, self.root / name, pool,
            handoff=self.root / "handoff", admit_until=deadline,
        )

    def test_source_order_survives_checkpoints_and_sealed_unit_reuses_bytes(self):
        mapper = self.api()
        texts = [f"judgment-{i}" for i in range(6)]
        cfg, unit = self.prepared(texts)
        pool = FixturePool()
        result = self.run_map(mapper, cfg, unit, pool)
        self.assertEqual(pool.seen, texts)
        self.assertEqual((result["documents"], result["chunks"], result["token_count"]), (6, 6, 72))
        path = self.store.get(result["assets"]["chunks"], self.root / "read")
        table = pq.read_table(path)
        self.assertEqual(table.column("chunk_text").to_pylist(), texts)
        self.assertEqual(table.column("embedding").to_pylist(), [vector(i) for i in range(6)])
        tag = result["assets"]["chunks"]["tag"]
        self.assertTrue(self.store.sealed(tag))
        self.assertFalse(any(name.startswith("claim-") for name in self.store.assets(tag)))
        again = self.run_map(mapper, cfg, unit, FixturePool(forbid=True), "again")
        self.assertEqual(again, result)

    def test_failed_upload_restores_exact_checkpoint_without_new_inference(self):
        mapper = self.api()
        cfg, unit = self.prepared([f"judgment-{i}" for i in range(4)])
        real_put = self.store.put

        def fail_checkpoint(tag, path, exclusive=False):
            if path.name.startswith("checkpoint-"):
                raise RuntimeError("simulated GitHub upload outage")
            return real_put(tag, path, exclusive)

        with patch.object(self.store, "put", side_effect=fail_checkpoint):
            with self.assertRaisesRegex(RuntimeError, "upload outage"):
                self.run_map(mapper, cfg, unit, FixturePool())
        pending = self.root / "handoff/pending.json"
        receipt = json.loads(pending.read_text())
        descriptor = receipt["payload"]
        self.assertEqual(receipt["execution"], "cpu-local")
        self.assertNotIn("claim", receipt)
        self.assertEqual(core.sha(pending.parent / descriptor["name"]), descriptor["sha256"])
        # A foreign receipt must not be trusted just because its file still hashes.
        pending.write_text(json.dumps(dict(receipt, config_hash="0" * 64)))
        with self.assertRaisesRegex(ValueError, "handoff"):
            self.run_map(mapper, cfg, unit, FixturePool(forbid=True), "wrong")
        pending.write_text(json.dumps(receipt))
        result = self.run_map(mapper, cfg, unit, FixturePool(forbid=True), "restarted")
        self.assertFalse(pending.exists())
        self.assertEqual(self.store.assets(descriptor["tag"])[descriptor["name"]], descriptor)
        self.assertEqual(result["chunks"], 4)

    def test_deadline_prefix_is_resumed_without_reordering_or_duplicate_chunks(self):
        mapper = self.api()
        texts = [f"judgment-{i}" for i in range(6)]
        cfg, unit = self.prepared(texts)
        first = FixturePool(limit=2)
        partial = self.run_map(mapper, cfg, unit, first)
        self.assertEqual((partial["status"], partial["completed_chunks"]), ("partial", 2))
        tag = core.release_tag("map", cfg, unit["unit_id"])
        self.assertIn("part-0-2.parquet", self.store.assets(tag))
        self.assertNotIn("manifest.json", self.store.assets(tag))
        second = FixturePool()
        result = self.run_map(mapper, cfg, unit, second, "resumed")
        self.assertEqual(first.seen + second.seen, texts)
        self.assertNotIn("checkpoint-0000.parquet", self.store.assets(tag))
        table = pq.read_table(self.store.get(result["assets"]["chunks"], self.root / "read"))
        self.assertEqual(table.column("embedding").to_pylist(), [vector(i) for i in range(6)])
        self.assertEqual(result["calibration"]["requests"], 6)
        self.assertEqual(result["calibration"]["retries"], 0)

    def test_expired_deadline_starts_no_inference_and_empty_documents_need_none(self):
        mapper = self.api()
        cfg, unit = self.prepared(["judgment-0"])
        result = self.run_map(mapper, cfg, unit, FixturePool(forbid=True), deadline=time.monotonic() - 1)
        self.assertEqual((result["status"], result["completed_chunks"]), ("partial", 0))
        cfg, unit = self.prepared([""])
        result = self.run_map(mapper, cfg, unit, FixturePool(forbid=True), "empty")
        self.assertEqual((result["documents"], result["chunks"], result["token_count"]), (1, 0, 0))

    def test_worker_deadline_receipt_reports_the_checkpoint_awaiting_handoff(self):
        self.api()
        cfg, unit = self.prepared(["judgment-0"])
        handoff = self.root / "worker-handoff"
        pending = handoff / core.digest(cfg) / unit["unit_id"] / "pending.json"
        pending.parent.mkdir(parents=True)
        pending.write_text("{}")  # The worker must report presence; Map validates its contents on resume.
        args = argparse.Namespace(
            scope="pilot", wave=0, worker_index=0, workers=1,
            receipts=self.root / "receipts", handoff_dir=handoff,
        )
        with patch.object(cli, "cpu_plan", return_value=[unit]), \
             patch.dict("os.environ", {"CORPUS_MAP_DEADLINE": "1"}), \
             patch.object(cli, "cpu_assets", side_effect=AssertionError("expired worker downloaded a model")):
            result = cli.run_cpu_worker(self.store, cfg, args, self.root)
        self.assertEqual(result["status"], "partial")
        receipt = json.loads((args.receipts / (unit["unit_id"] + ".json")).read_text())
        self.assertTrue(receipt["requires_handoff"])

    def test_bucket_reuses_one_pool_and_skips_model_setup_after_completion(self):
        self.api()
        cfg, first = self.prepared(["judgment-0"])
        _, second = self.prepared(["judgment-1"])
        units, created = [first, second], []

        class ManagedFixturePool(FixturePool):
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def pool_factory(config, model_dir, cpu_sets):
            self.assertEqual(cpu_sets, ((2, 4, 6, 8),))
            pool = ManagedFixturePool()
            created.append(pool)
            return pool

        args = argparse.Namespace(
            scope="pilot", wave=0, worker_index=0, workers=1,
            receipts=self.root / "receipts", handoff_dir=self.root / "worker-handoff",
        )
        with patch.object(cli, "cpu_plan", return_value=units), \
             patch.dict("os.environ", {"CORPUS_MAP_DEADLINE": str(int(time.time()) + 600)}), \
             patch("os.sched_getaffinity", return_value={2, 4, 6, 8}), \
             patch.object(cli, "cpu_assets", return_value=self.root), \
             patch("scripts.corpus.cpu_e5.CpuPool", side_effect=pool_factory, create=True):
            result = cli.run_cpu_worker(self.store, cfg, args, self.root)
        self.assertEqual((result["status"], result["completed_units"]), ("complete", 2))
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].seen, ["judgment-0", "judgment-1"])
        for unit, index in [(first, 0), (second, 1)]:
            receipt = json.loads((args.receipts / (unit["unit_id"] + ".json")).read_text())
            path = self.store.get(receipt["assets"]["chunks"], self.root / "inspect")
            self.assertEqual(pq.read_table(path).column("embedding").to_pylist(), [vector(index)])
        with patch.object(cli, "cpu_plan", return_value=units), \
             patch.object(cli, "cpu_assets", side_effect=AssertionError("completed bucket downloaded a model")), \
             patch("scripts.corpus.cpu_e5.CpuPool", side_effect=AssertionError("completed bucket loaded a model"), create=True):
            again = cli.run_cpu_worker(self.store, cfg, args, self.root)
        self.assertEqual((again["status"], again["completed_units"]), ("complete", 2))


class CpuDispatchTests(unittest.TestCase):
    def test_worker_partition_is_stable_and_covers_each_unit_once(self):
        split = getattr(cli, "cpu_worker_units", None)
        self.assertIsNotNone(split, "CPU worker partition is not implemented")
        units = [{"unit_id": f"unit-{i}"} for i in range(43)]
        buckets = [split(units, i, 20) for i in range(20)]
        self.assertEqual([u["unit_id"] for u in buckets[0]], ["unit-0", "unit-20", "unit-40"])
        self.assertEqual([u["unit_id"] for u in buckets[19]], ["unit-19", "unit-39"])
        self.assertEqual(len({u["unit_id"] for b in buckets for u in b}), 43)
        self.assertEqual(sum(map(len, buckets)), 43)
        with self.assertRaises(ValueError):
            split(units, 20, 20)
        with self.assertRaises(ValueError):
            split(units, 0, 21)

    def test_full_cpu_gate_rejects_missing_ui_rag_or_remote_profile_proof(self):
        check = getattr(cli, "verify_cpu_pilot_evidence", None)
        self.assertIsNotNone(check, "CPU correctness gate is not implemented")
        cfg = core.configuration(CPU_MODEL)
        pilot_sha = "a" * 64
        evidence = {
            "schema_version": 1,
            "config_hash": core.digest(cfg),
            "pilot_sha256": pilot_sha,
            "ui_smoke_passed": True,
            "rag_smoke_passed": True,
            "polish_retrieval_passed": True,
            "rag_citations_verified": True,
            "evidence_ref": "fixture://actual-ui-rag-report",
            "verified_at_utc": "2026-12-01T00:00:00Z",
            "query_encoder": {
                "execution": "remote",
                "profile_hash": core.digest(cfg),
                "model_sha256": cfg["model_sha256"],
                "tokenizer_sha256": cfg["tokenizer_sha256"],
                "evidence_ref": "fixture://query-encoder-attestation",
            },
        }
        check(evidence, pilot_sha, cfg)
        for field in ["ui_smoke_passed", "rag_smoke_passed", "polish_retrieval_passed", "rag_citations_verified"]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(dict(evidence, **{field: False}), pilot_sha, cfg)
        with self.assertRaises(ValueError):
            check(dict(evidence, pilot_sha256="b" * 64), pilot_sha, cfg)
        with self.assertRaises(ValueError):
            check(dict(evidence, query_encoder=dict(evidence["query_encoder"], profile_hash="b" * 64)), pilot_sha, cfg)
        with self.assertRaises(ValueError):
            check(dict(evidence, query_encoder=dict(evidence["query_encoder"], execution="nas")), pilot_sha, cfg)
        with self.assertRaises(ValueError):
            check({}, pilot_sha, cfg)

    def test_cpu_plan_never_uses_vertex_financial_or_authentication_gates(self):
        plan = getattr(cli, "cpu_plan", None)
        self.assertIsNotNone(plan, "CPU planning branch is not implemented")
        cfg = core.configuration(CPU_MODEL)
        units = [{"unit_id": "court-000-0000"}, {"unit_id": "nsa-000-0000"}, {"unit_id": "raw_000-0000"}]
        report = {"config": cfg, "config_hash": core.digest(cfg), "totals": {"documents": 2691850}, "units": units}
        args = argparse.Namespace(scope="pilot", wave=0)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict("os.environ", {}, clear=True), \
             patch.object(cli, "read_sealed", return_value=report), \
             patch.object(cli, "gate", side_effect=AssertionError("Vertex budget gate called")), \
             patch.object(cli, "bind_limits", side_effect=AssertionError("Vertex allocation called")), \
             patch.object(cli, "bind_project", side_effect=AssertionError("Vertex project called")), \
             patch.object(cli, "adc", side_effect=AssertionError("ADC called")):
            self.assertEqual(plan(object(), cfg, args, Path(tmp)), units)
            # Full cannot reuse the free/pilot branch to bypass the real UI/RAG gate.
            with patch.object(cli, "require_cpu_pilot", side_effect=ValueError("CPU gate not satisfied")):
                with self.assertRaisesRegex(ValueError, "CPU gate"):
                    plan(object(), cfg, argparse.Namespace(scope="full", wave=0), Path(tmp))


if __name__ == "__main__":
    unittest.main()
