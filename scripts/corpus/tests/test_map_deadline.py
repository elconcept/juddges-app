import asyncio
import json
import shutil
import time
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.corpus import cli, core, mapping, release, vertex


def prepare_unit(root, store, cfg, texts):
    rows = [{"judgment_id": text, "full_text": text} for text in texts]
    source = root / "source.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    spec = {
        "dataset": "unified",
        "dataset_id": "fixture",
        "config": "pl-nsa",
        "split": "train",
        "key": "nsa-test",
        "revision": "a" * 40,
        "path": source.name,
        "rows": len(rows),
        "selection": {},
        "selected_rows": len(rows),
        "size": source.stat().st_size,
        "lfs_sha256": core.sha(source),
    }
    return cli.prepare_one(store, cfg, spec, root / "prepare", source)["units"][0]


def prediction_response(group):
    return httpx.Response(
        200,
        json={
            "predictions": [
                {
                    "embeddings": {
                        "values": [1] + [0] * 767,
                        "statistics": {"token_count": 1, "truncated": False},
                    }
                }
                for _ in group
            ]
        },
    )


class MapDeadlineTests(unittest.TestCase):
    def test_normal_deadline_drains_paid_batches_then_resumes_one_original_claim(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = core.configuration()
            store = release.LocalStore(root / "releases")
            texts = [f"judgment-{i:02d}" for i in range(64)]
            unit = prepare_unit(root, store, cfg, texts)
            tag = core.release_tag("map", cfg, unit["unit_id"])
            calls = []

            async def run(number, handoff, cutoff):
                async def reply(req):
                    group = [r["content"] for r in json.loads(req.content)["instances"]]
                    calls.extend(group)
                    if cutoff and len(calls) >= cutoff:
                        # This dispatched request succeeds after the cutoff while siblings queue.
                        predictor.admit_until = time.monotonic() - 1
                        await asyncio.sleep(0.02)
                    return prediction_response(group)

                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(reply)
                ) as client:
                    predictor = vertex.Predictor(
                        cfg, "p", "l", 1e10, 1e10, client, lambda: "test"
                    )
                    return await mapping.map_unit(
                        release.LocalStore(store.root),
                        cfg,
                        unit,
                        root / number,
                        predictor.predict,
                        handoff=handoff,
                    )

            first = root / "first-artifact"
            result = asyncio.run(run("runner1", first, 40))
            self.assertEqual(result["status"], "partial")
            self.assertEqual(calls, texts[:40])
            self.assertTrue((first / "pending.json").is_file())
            original_claim = store.assets(tag)["claim-0000.json"]
            shutil.rmtree(root / "runner1")
            second = root / "second-artifact"
            shutil.copytree(first, second)
            result = asyncio.run(run("runner2", second, 45))
            self.assertEqual(result["status"], "partial")
            self.assertEqual(calls, texts[:45])
            with self.assertRaisesRegex(ValueError, "generation|consumed"):
                asyncio.run(run("stale", first, None))
            self.assertEqual(calls, texts[:45])
            third = root / "third-artifact"
            shutil.copytree(second, third)
            result = asyncio.run(run("runner3", third, None))
            self.assertEqual(result["chunks"], 64)
            self.assertEqual(Counter(calls), Counter(texts))
            inventory = store.assets(tag)
            self.assertEqual(
                {n: a for n, a in inventory.items() if n.startswith("claim-")},
                {"claim-0000.json": original_claim},
            )
            self.assertEqual(
                len([n for n in inventory if n.startswith("continue-")]), 2
            )
            marker = release.read_json(
                store, tag, "continue-0000-0001.json", root / "inspect"
            )
            self.assertEqual(marker["claim"], original_claim)
            self.assertEqual(marker["receipt_sha256"], core.sha(first / "pending.json"))
            self.assertEqual(
                marker["payload_sha256"], core.sha(first / "inflight.parquet")
            )
            self.assertEqual(asyncio.run(run("already-ready", first, None)), result)
            self.assertEqual(Counter(calls), Counter(texts))

    def test_ambiguous_send_is_charged_as_retry_after_authorization_expiry(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = core.configuration()
            store = release.LocalStore(root / "releases")
            texts = [f"judgment-{i:02d}" for i in range(60)] + list("ABCD")
            unit = prepare_unit(root, store, cfg, texts)
            calls = []
            expired = False

            def authorize():
                if expired:
                    raise ValueError("credit evidence expired")

            async def reply(req):
                nonlocal expired
                group = [r["content"] for r in json.loads(req.content)["instances"]]
                calls.append(group)
                if group == list("ABCD") and calls.count(group) == 1:
                    expired = True
                    raise httpx.ReadTimeout("response lost after sending", request=req)
                return prediction_response(group)

            async def run(directory, handoff):
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(reply)
                ) as client:
                    predictor = vertex.Predictor(
                        cfg,
                        "p",
                        "l",
                        1e10,
                        1e10,
                        client,
                        lambda: "test",
                        authorize=authorize,
                    )
                    return await mapping.map_unit(
                        release.LocalStore(store.root),
                        cfg,
                        unit,
                        root / directory,
                        predictor.predict,
                        handoff=handoff,
                    )

            first = root / "saved"
            with patch("random.uniform", return_value=0):
                paused = asyncio.run(run("first", first))
            self.assertEqual(paused["completed_chunks"], 60)
            self.assertTrue(paused["requires_handoff"])
            tag = core.release_tag("map", cfg, unit["unit_id"])
            self.assertNotIn("manifest.json", store.assets(tag))
            table = pq.read_table(first / "inflight.parquet")
            state = json.loads(table.schema.metadata[b"progress"])
            self.assertEqual(state["sent"], [1] * 13)
            self.assertEqual(state["done"], [True] * 12 + [False])
            recovered = root / "recovered"
            shutil.copytree(first, recovered)
            shutil.rmtree(root / "first")
            expired = False
            result = asyncio.run(run("second", recovered))
            self.assertEqual(result["calibration"]["requests"], 14)
            self.assertEqual(result["calibration"]["retries"], 1)
            self.assertEqual(calls[:-1], [texts[i : i + 5] for i in range(0, 64, 5)])
            self.assertEqual(calls[-1], list("ABCD"))
            self.assertEqual(sum(n.startswith("claim-") for n in store.assets(tag)), 1)

    def test_rate_wait_and_request_wall_bound_leave_exact_unsent_and_ambiguous_counts(
        self,
    ):
        async def exercise():
            results = []

            async def hanging(req):
                results.append(req)
                await asyncio.sleep(10)
                raise AssertionError("expired request never returned a response")

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(hanging)
            ) as client:
                predictor = vertex.Predictor(
                    core.configuration(),
                    "p",
                    "l",
                    1000,
                    2000000,
                    client,
                    lambda: "test",
                )
                predictor.admit_until = time.monotonic() + 0.35
                predictor.next_request = time.monotonic() + 60
                with self.assertRaises(vertex.PredictionPaused) as unsent:
                    await predictor.predict(["q"], self.fail)
                self.assertEqual(unsent.exception.sent, 0)
                self.assertEqual(results, [])
                predictor.next_request = 0
                with (
                    patch.object(vertex, "REQUEST_SECONDS", 0.02),
                    patch("random.uniform", return_value=60),
                    self.assertRaises(vertex.PredictionPaused) as ambiguous,
                ):
                    await predictor.predict(["q"], self.fail)
                self.assertEqual(ambiguous.exception.sent, 1)
                self.assertGreater(ambiguous.exception.not_before, time.time() + 55)
                self.assertEqual(len(results), 1)

        asyncio.run(exercise())
