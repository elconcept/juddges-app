"""Remote query HTTP contracts using a fake encoder; no model or network."""

import asyncio
from contextlib import asynccontextmanager
import importlib
import json
import math
from pathlib import Path
import struct
import threading
import unittest
from unittest.mock import patch

import httpx

from scripts.corpus.core import configuration, digest
from scripts.corpus.cpu_e5 import MODEL


class FixtureEncoder:
    def __init__(self):
        self.calls = []
        self.result = [*struct.unpack("<2f", struct.pack("<2f", .6, .8)), *([0.0] * 766)], 12
        self.error = None

    def embed_one(self, text, task="query"):
        self.calls.append((text, task))
        if self.error:
            raise self.error
        return self.result


class QueryEncoderApiTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cfg = configuration(MODEL)
        self.hash = digest(self.cfg)

    def api(self):
        try:
            return importlib.import_module("deploy.query_encoder.server")
        except ModuleNotFoundError as ex:
            self.fail(f"Query HTTP service is not implemented: {ex}")

    def payload(self, **changes):
        return dict(schema_version=1, config_hash=self.hash, task="query", text="Czy wyrok jest prawomocny?") | changes

    @asynccontextmanager
    async def client(self, encoder, **options):
        app = self.api().create_app(encoder=encoder, expected_config_hash=self.hash, **options)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
                yield client

    async def test_health_never_infers_and_raw_tasks_delegate_without_another_prefix(self):
        encoder = FixtureEncoder()
        async with self.client(encoder) as client:
            for path in ("/health", "/health", "/healthz"):
                response = await client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["config_hash"], self.hash)
            self.assertEqual(encoder.calls, [])
            for task, text in [("query", "Żółw 😀 — pytanie"), ("document", " \n\t")]:
                request = self.payload()
                request.update(task=task, text=text)
                response = await client.post("/v1/embedding", json=request)
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result, {
                    "schema_version": 1, "config_hash": self.hash,
                    "model": self.cfg["model"], "profile": self.cfg["profile"],
                    "task": task, "dimensions": self.cfg["dimensions"],
                    "token_count": 12, "truncated": False, "encoding": "float32",
                    "embedding": encoder.result[0],
                })
            self.assertEqual(encoder.calls, [("Żółw 😀 — pytanie", "query"), (" \n\t", "document")])

    async def test_production_startup_receipt_uses_encoder_thread_once_and_health_does_not_repeat_it(self):
        api = self.api()
        original = api._startup_receipt
        encoder, threads = FixtureEncoder(), []

        def construct(*_args):
            threads.append(threading.get_ident())
            return encoder

        def collect(*args):
            threads.append(threading.get_ident())
            return original(*args)

        versions = {name: self.cfg[name + "_version"] for name in ("onnxruntime", "numpy", "tokenizers")}
        with patch.object(api, "E5Encoder", side_effect=construct), patch.object(api, "_startup_receipt", side_effect=collect), \
                patch.object(api.importlib.metadata, "version", side_effect=versions.__getitem__), patch("builtins.print") as output:
            app = api.create_app(expected_config_hash=self.hash)
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
                    for _ in range(3):
                        self.assertEqual((await client.get("/health")).status_code, 200)
            output.assert_called_once()
            receipt = json.loads(output.call_args.args[0])
        self.assertEqual(threads[0], threads[1])
        self.assertNotEqual(threads[0], threading.get_ident())
        self.assertEqual(encoder.calls, [])
        self.assertEqual(set(receipt), {"severity", "event", "config_hash", "model", "profile", "model_sha256", "runtime", "hardware"})
        self.assertEqual(receipt["config_hash"], self.hash)
        self.assertEqual(receipt["model_sha256"], self.cfg["model_sha256"])
        self.assertEqual(receipt["runtime"]["packages"], versions)
        self.assertTrue(receipt["hardware"]["affinity"])
        self.assertTrue(receipt["hardware"]["cpu_models"])
        with patch("builtins.print") as output:
            async with self.client(FixtureEncoder()):
                pass
            output.assert_not_called()

    async def test_wrong_hash_and_profile_json_hash_are_rejected_before_encoder(self):
        encoder = FixtureEncoder()
        profile = Path(__file__).resolve().parents[2] / "scripts/corpus/profiles" / f"{self.cfg['profile']}.json"
        profile_only_hash = digest(json.loads(profile.read_text()))
        self.assertNotEqual(profile_only_hash, self.hash)
        async with self.client(encoder) as client:
            for wrong_hash in ("0" * 64, profile_only_hash):
                request = self.payload()
                request["config_hash"] = wrong_hash
                response = await client.post("/v1/embedding", json=request)
                self.assertEqual(response.status_code, 409)
            self.assertEqual(encoder.calls, [])

    async def test_strict_single_text_schema_rejects_bad_inputs_without_inference(self):
        encoder = FixtureEncoder()
        valid = self.payload()
        bad = [[], [valid], {}, dict(valid, batch=["x"]), dict(valid, schema_version=True),
               dict(valid, schema_version=2), dict(valid, config_hash=1), dict(valid, task="wrong"),
               dict(valid, task=None), dict(valid, text=["x"]), dict(valid, text=1),
               dict(valid, text=""), dict(valid, text=" \n"), dict(valid, text="x\x00y"),
               dict(valid, text="\ud800")]
        async with self.client(encoder) as client:
            for request in bad:
                with self.subTest(request=request):
                    response = await client.post("/v1/embedding", content=json.dumps(request),
                                                 headers={"Content-Type": "application/json"})
                    self.assertEqual(response.status_code, 422, response.text)
            self.assertEqual(encoder.calls, [])

    async def test_malformed_and_oversized_streamed_body_is_bounded_before_encoder(self):
        encoder = FixtureEncoder()
        async with self.client(encoder) as client:
            for raw in [b"{", b"\xff", b'{"text":"x","text":"y"}', b'{"text":NaN}']:
                response = await client.post("/v1/embedding", content=raw, headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, 400)
            response = await client.post("/v1/embedding", content="plain text")
            self.assertEqual(response.status_code, 415)

            async def oversized():
                yield b" " * (self.api().MAX_BODY_BYTES // 2)
                yield b" " * (self.api().MAX_BODY_BYTES // 2 + 1)

            response = await client.post("/v1/embedding", content=oversized(), headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 413)
            self.assertEqual(encoder.calls, [])

    async def test_token_overflow_is_422_with_no_truncation_or_error_text_leak(self):
        encoder = FixtureEncoder()
        secret_text = "very-private-query " * 1000
        encoder.error = ValueError("CPU input exceeds token limit; re-chunk instead of truncating")
        request = self.payload()
        request["text"] = secret_text
        async with self.client(encoder) as client:
            response = await client.post("/v1/embedding", json=request)
            self.assertEqual(response.status_code, 422)
            self.assertEqual(encoder.calls, [(secret_text, "query")])
            self.assertNotIn("very-private", response.text)
            encoder.error = RuntimeError("credential-or-query-secret")
            response = await client.post("/v1/embedding", json=request)
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("credential-or-query-secret", response.text)

    async def test_bad_output_dimensions_nonfinite_norm_or_tokens_fail_closed(self):
        encoder = FixtureEncoder()
        good = encoder.result[0]
        async with self.client(encoder) as client:
            for vector, tokens in [(good[:-1], 12), ([math.nan, *good[1:]], 12),
                                   ([math.inf, *good[1:]], 12), ([0.0] * 768, 12),
                                   (["1", *([0.0] * 767)], 12), (good, 0), (good, 513), (good, True)]:
                encoder.result = vector, tokens
                response = await client.post("/v1/embedding", json=self.payload())
                self.assertEqual(response.status_code, 503, response.text)

    async def test_wrong_expected_hash_and_failed_startup_stay_unready(self):
        api = self.api()
        for expected, error in [("0" * 64, None), (self.hash, RuntimeError("private startup details"))]:
            with patch.object(api, "E5Encoder", side_effect=error or AssertionError("must not construct")) as factory:
                app = api.create_app(expected_config_hash=expected)
                async with app.router.lifespan_context(app):
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://fixture") as client:
                        self.assertEqual((await client.get("/health")).status_code, 503)
                        response = await client.post("/v1/embedding", json=self.payload())
                        self.assertEqual(response.status_code, 503)
                        self.assertNotIn("private startup details", response.text)
                self.assertEqual(factory.call_count, int(error is not None))

    async def test_one_inference_at_a_time_and_health_remains_local(self):
        class BlockingEncoder(FixtureEncoder):
            def __init__(self):
                super().__init__()
                self.started, self.release = threading.Event(), threading.Event()

            def embed_one(self, text, task="query"):
                self.started.set()
                if not self.release.wait(3):
                    raise TimeoutError("fixture was not released")
                return super().embed_one(text, task)

        encoder = BlockingEncoder()
        async with self.client(encoder) as client:
            first = asyncio.create_task(client.post("/v1/embedding", json=self.payload()))
            try:
                self.assertTrue(await asyncio.to_thread(encoder.started.wait, 2))
                second = await client.post("/v1/embedding", json=self.payload())
                self.assertEqual(second.status_code, 503)
                self.assertEqual((await client.get("/health")).status_code, 200)
            finally:
                encoder.release.set()
            self.assertEqual((await first).status_code, 200)
            self.assertEqual(len(encoder.calls), 1)

    async def test_cancelled_request_does_not_admit_more_work_while_native_call_runs(self):
        class BlockingEncoder(FixtureEncoder):
            def __init__(self):
                super().__init__()
                self.started, self.release = threading.Event(), threading.Event()

            def embed_one(self, text, task="query"):
                self.started.set()
                if not self.release.wait(3):
                    raise TimeoutError("fixture was not released")
                return super().embed_one(text, task)

        encoder = BlockingEncoder()
        async with self.client(encoder) as client:
            first = asyncio.create_task(client.post("/v1/embedding", json=self.payload()))
            try:
                self.assertTrue(await asyncio.to_thread(encoder.started.wait, 2))
                first.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first
                response = await asyncio.wait_for(client.post("/v1/embedding", json=self.payload()), .2)
                self.assertEqual(response.status_code, 503)
            finally:
                encoder.release.set()



if __name__ == "__main__":
    unittest.main()
