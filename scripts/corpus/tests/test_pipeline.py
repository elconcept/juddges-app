import asyncio
import datetime as dt
import hashlib
import importlib.util
import itertools
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


class CorpusTest(unittest.TestCase):
    def api(self, module):
        name = "scripts.corpus." + module
        self.assertIsNotNone(
            importlib.util.find_spec(name), "missing implementation " + name
        )
        return __import__(name, fromlist=["*"])

    def test_windows_are_original_utf8_byte_ranges(self):
        p = self.api("core")
        self.assertEqual(
            list(p.windows("ab😀cdefż", 7, 3)), [(0, 7, "ab😀c"), (6, 12, "cdefż")]
        )
        self.assertEqual(list(p.windows("")), [])
        for s in [None, 0, "  ", "a\x00b"]:
            with self.assertRaises(ValueError):
                list(p.windows(s))
        source = ("żółw😀" * 1000).encode()
        spans = list(p.windows(source.decode()))
        for left, right, txt in spans:
            self.assertEqual(source[left:right].decode(), txt)
            self.assertLessEqual(right - left, 1800)
        self.assertEqual((spans[0][0], spans[-1][1]), (0, len(source)))
        for a, b in itertools.pairwise(spans):
            self.assertIn(a[1] - b[0], range(157, 161))

    def test_sources_and_wave_bounds(self):
        p = self.api("core")
        sources = p.sources()
        self.assertEqual(len(sources), 60)
        self.assertEqual(sum(s["selected_rows"] for s in sources), 2691850)
        self.assertEqual(len([s for s in sources if s["selection"]]), 5)
        self.assertEqual(p.wave(list(range(401)), 2), [400])
        with self.assertRaises(ValueError):
            p.wave([1], -1)

    def test_prepare_preserves_raw_identity_offsets_and_exact_counts(self):
        p = self.api("prepare")
        c = self.api("core")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "raw.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {"_id": "other", "text": "ignored", "signature": "same"},
                        {"_id": "III/Ż /4", "text": "Próba 😀", "signature": "same"},
                    ]
                ),
                path,
            )
            src = {
                "key": "raw_09",
                "dataset": "raw",
                "dataset_id": "JuDDGES/pl-court-raw-enriched",
                "config": "default",
                "split": "train",
                "path": "data/raw_09.parquet",
                "revision": "a" * 40,
                "rows": 2,
                "selection": {1: "III/Ż /4"},
                "selected_rows": 1,
                "size": path.stat().st_size,
                "lfs_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            result = p.prepare(path, src, c.configuration(), root / "out")
            self.assertEqual(result["totals"]["documents"], 1)
            self.assertEqual(result["totals"]["input_characters"], 7)
            self.assertEqual(result["totals"]["input_bytes"], 11)
            (unit,) = result["units"]
            (doc,) = pq.read_table(
                root / "out" / unit["assets"]["documents"]["name"]
            ).to_pylist()
            self.assertEqual(
                (
                    doc["source_id"],
                    doc["source_row"],
                    doc["case_number"],
                    doc["full_text"],
                ),
                ("III/Ż /4", 1, "same", "Próba 😀"),
            )
            self.assertEqual(json.loads(doc["metadata"])["_id"], "III/Ż /4")
            with self.assertRaises(ValueError):
                p.prepare(
                    path,
                    dict(src, selection={1: "wrong"}),
                    c.configuration(),
                    root / "invalid",
                )
            with self.assertRaises(ValueError):
                p.prepare(
                    path,
                    dict(src, lfs_sha256="0" * 64),
                    c.configuration(),
                    root / "invalid",
                )

    def test_embedding_contract(self):
        v = self.api("vertex")
        c = self.api("core")
        cfg = c.configuration()
        payload = v.payload(["tekst"], cfg)
        self.assertEqual(
            payload,
            {
                "instances": [{"content": "tekst", "task_type": "RETRIEVAL_DOCUMENT"}],
                "parameters": {"autoTruncate": False},
            },
        )
        self.assertEqual(
            v.payload(["tekst"], c.configuration("gemini-embedding-001"))["parameters"][
                "outputDimensionality"
            ],
            768,
        )
        with self.assertRaises(ValueError):
            v.payload(["a", "b"], c.configuration("gemini-embedding-001"))
        values = [3, 4] + [0] * 766

        def reply(vals, trunc=False):
            return {
                "predictions": [
                    {
                        "embeddings": {
                            "values": vals,
                            "statistics": {"truncated": trunc, "token_count": 2},
                        }
                    }
                ]
            }

        [(blob, tokens)] = v.decode(reply(values), 1)
        self.assertEqual((len(blob), tokens), (1536, 2))
        self.assertAlmostEqual(struct.unpack_from("<e", blob)[0], 0.6, 3)
        for bad in [
            reply([0] * 768),
            reply([1]),
            reply([math.inf] * 768),
            reply(values, True),
            {"predictions": []},
        ]:
            with self.assertRaises(ValueError):
                v.decode(bad, 1)

    def test_budget_requires_evidence_and_caps_whole_scope_including_retries(self):
        b = self.api("budget")
        c = self.api("core")
        cfg = c.configuration()
        today = dt.date(2026, 11, 30)
        evidence = {
            "budget_verified": True,
            "project": "proj",
            "location": "europe-west1",
            "config_hash": c.digest(cfg),
            "model": cfg["model"],
            "eligible_credit_usd": "280",
            "online_usd_per_1000_characters": "0.000025",
            "embedding_budget_usd": "270",
            "sku_verified": True,
            "evidence_ref": "billing-export-01",
            "expires_on": "2026-12-30",
            "rpm": 1000,
            "tpm": 2000000,
        }
        units = [{"input_characters": 10_000_000_000}]
        for bad in [
            None,
            dict(evidence, eligible_credit_usd="0"),
            dict(evidence, project="other"),
            dict(evidence, embedding_budget_usd="NaN"),
            dict(evidence, embedding_budget_usd="271"),
        ]:
            with self.assertRaises(ValueError):
                b.gate(
                    cfg,
                    [{"input_characters": 1000}],
                    bad,
                    "proj",
                    "europe-west1",
                    today,
                )
        with self.assertRaises(ValueError):
            b.gate(cfg, units, evidence, "proj", "europe-west1", today)
        self.assertGreater(
            b.gate(
                cfg,
                [{"input_characters": 1000}],
                evidence,
                "proj",
                "europe-west1",
                today,
            ),
            0,
        )
        with self.assertRaises(ValueError):
            b.gate(
                cfg,
                [{"input_characters": 1000}],
                dict(evidence, expires_on="2028-01-01"),
                "proj",
                "europe-west1",
                dt.date(2027, 4, 1),
            )

    def test_immutable_collision_and_resume(self):
        r = self.api("release")
        m = self.api("mapping")
        c = self.api("core")
        p = self.api("prepare")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = r.LocalStore(root / "releases")
            config = c.configuration()
            path = root / "one.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "judgment_id": "I/2",
                            "docket_number": "D",
                            "full_text": "x" * 2000,
                        }
                    ]
                ),
                path,
            )
            src = {
                "key": "test",
                "dataset": "unified",
                "dataset_id": "Js",
                "config": "pl-nsa",
                "split": "train",
                "path": "one.parquet",
                "revision": "a" * 40,
                "rows": 1,
                "selection": {},
                "selected_rows": 1,
                "size": path.stat().st_size,
                "lfs_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            out = root / "out"
            report = p.prepare(path, src, config, out)
            (unit,) = report["units"]
            a = unit["assets"]["documents"]
            store.put(a["tag"], out / a["name"])
            store.seal(a["tag"])

            async def predict(texts, allow_retry):
                return [(b"\x00\x3c" + bytes(1534), len(t)) for t in texts]

            first = asyncio.run(m.map_unit(store, config, unit, root / "m", predict))
            self.assertEqual(first["chunks"], 2)

            async def fail(*a):
                raise AssertionError(
                    "already complete; a repeated predict is chargeable"
                )

            again = asyncio.run(m.map_unit(store, config, unit, root / "retry", fail))
            self.assertEqual(first, again)
            other = root / a["name"]
            other.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                store.put(a["tag"], other)

    def test_checkpoint_loss_is_charged_against_durable_envelope(self):
        m = self.api("mapping")
        r = self.api("release")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = r.LocalStore(root / "releases")
            # A runner dies after claim and before checkpoint. The next runner can
            # cover one bounded replay; a third reservation would exceed the unit.
            for _ in range(2):
                m.reserve(store, "tag", root, 0, 100, 220)
            with self.assertRaises(ValueError):
                m.reserve(store, "tag", root, 0, 100, 220)

    def test_vertex_retries_use_reserved_characters_and_reject_truncation(self):
        import httpx

        v = self.api("vertex")
        c = self.api("core")
        attempts = []
        charges = []

        def route(req):
            attempts.append(req)
            if len(attempts) == 1:
                return httpx.Response(429, headers={"Retry-After": "0"})
            return httpx.Response(
                200,
                json={
                    "predictions": [
                        {
                            "embeddings": {
                                "statistics": {"truncated": False, "token_count": 1},
                                "values": [1] + [0] * 767,
                            }
                        }
                    ]
                },
            )

        async def run():
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(route)
            ) as client:
                predictor = v.Predictor(
                    c.configuration(),
                    "proj",
                    "us-central1",
                    60000000,
                    60000000000,
                    client,
                    lambda: "sample",
                )
                return await predictor.predict(["ż"], charges.append)

        result = asyncio.run(run())
        self.assertEqual(len(result), 1)
        self.assertEqual(charges, [1])
        self.assertEqual(len(attempts), 2)

    def test_cli_census_rejects_duplicate_missing_or_inconsistent_source(self):
        q = self.api("cli")
        c = self.api("core")
        cfg = c.configuration()
        one = {"key": "x", "selected_rows": 2, "revision": "r", "lfs_sha256": "s"}
        counters = {
            "documents": 2,
            "metadata_only_documents": 0,
            "chunks": 3,
            "text_bytes": 5,
            "text_characters": 5,
            "input_bytes": 6,
            "input_characters": 6,
            "nonspace_characters": 6,
        }
        unit = {
            "unit_id": "x-0000",
            "config_hash": c.digest(cfg),
            **counters,
            "assets": {
                "documents": {
                    "tag": c.release_tag("prepare", cfg, "x"),
                    "name": "x-0000.documents.parquet",
                    "sha256": "a" * 64,
                    "bytes": 84,
                }
            },
        }
        report = {
            "source": "x",
            "source_sha256": "s",
            "revision": "r",
            "config_hash": c.digest(cfg),
            "totals": counters,
            "units": [unit],
        }
        self.assertEqual(q.census([one], [report], cfg)["totals"]["documents"], 2)
        for reports in [
            [],
            [report, report],
            [dict(report, units=[unit, unit])],
            [dict(report, source_sha256="wrong")],
        ]:
            with self.assertRaises(ValueError):
                q.census([one], reports, cfg)
