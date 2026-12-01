import argparse
import asyncio
import datetime as dt
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from scripts.corpus import budget, cli, core, mapping, prepare, release, vertex


class ReviewTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.out = Path(d.name)
        self.cfg = core.configuration()
        self.store = release.LocalStore(self.out / "store")
        self.src = {
            "key": "court-test",
            "dataset": "unified",
            "dataset_id": "test/ds",
            "config": "pl-court",
            "revision": "0" * 40,
            "split": "train",
            "path": "test.parquet",
            "rows": 1,
            "selection": {},
            "selected_rows": 1,
        }

    def test_empty_judgment_maps_without_a_prediction_or_claim(self):
        path = self.out / "empty-source.parquet"
        row = {"judgment_id": "/doc/6BB6D41803", "full_text": "", "court_name": "NSA"}
        pq.write_table(pa.Table.from_pylist([row]), path)
        src = dict(self.src, size=path.stat().st_size, lfs_sha256=core.sha(path))
        report = cli.prepare_one(self.store, self.cfg, src, self.out / "prepared", path)
        (unit,) = cli.census([src], [report], self.cfg)["units"]

        async def predict(*args):
            self.fail("metadata-only input must never call Vertex")

        with self.assertRaisesRegex(ValueError, "census"):
            asyncio.run(
                mapping.map_unit(
                    self.store,
                    self.cfg,
                    dict(unit, metadata_only_documents=0),
                    self.out / "wrong-count",
                    predict,
                )
            )
        result = asyncio.run(
            mapping.map_unit(self.store, self.cfg, unit, self.out / "map", predict)
        )
        self.assertEqual(
            (
                result["documents"],
                result["metadata_only_documents"],
                result["chunks"],
                result["token_count"],
            ),
            (1, 1, 0, 0),
        )
        self.assertEqual(result["calibration"]["requests"], 0)
        inventory = self.store.assets(result["assets"]["chunks"]["tag"])
        self.assertFalse(any(name.startswith("claim-") for name in inventory))

    def test_post_prediction_limit_recovers_exact_checkpoint_in_fresh_process(self):
        import shutil

        path = self.out / "input.parquet"
        pq.write_table(
            pa.Table.from_pylist([{"judgment_id": "I/1", "full_text": "source"}]), path
        )
        report = cli.prepare_one(
            self.store,
            self.cfg,
            dict(self.src, size=path.stat().st_size, lfs_sha256=core.sha(path)),
            self.out / "prepared",
            path,
        )
        (unit,) = report["units"]
        tag = core.release_tag("map", self.cfg, unit["unit_id"])
        handoff = self.out / "handoff"
        calls = []

        async def predict(texts, allow_retry):
            calls.append(texts)
            return [(b"\x00\x3c" + bytes(1534), 1)]

        put = self.store.put

        def blocked(tag, path, exclusive=False):
            if path.name.startswith("checkpoint-"):
                import os

                with patch.dict(
                    os.environ,
                    GITHUB_REPOSITORY="owner/repo",
                    GITHUB_SHA="a" * 40,
                    GH_TOKEN="fixture",
                ):
                    github = release.GitHubStore()
                    github.releases[tag] = {
                        "isDraft": True,
                        "apiUrl": "https://api.github.com/repos/owner/repo/releases/42",
                        "uploadUrl": "https://uploads.github.com/repos/owner/repo/releases/42/assets{?name,label}",
                    }
                    github.cache[tag] = {}
                    with patch(
                        "httpx.post",
                        return_value=httpx.Response(
                            429, headers={"Retry-After": "10000"}
                        ),
                    ):
                        github.put(tag, path)
            return put(tag, path, exclusive=exclusive)

        with (
            patch.object(self.store, "put", blocked),
            self.assertRaisesRegex(RuntimeError, "retry deadline"),
        ):
            asyncio.run(
                mapping.map_unit(
                    self.store,
                    self.cfg,
                    unit,
                    self.out / "first",
                    predict,
                    handoff=handoff,
                )
            )
        shutil.rmtree(self.out / "first")
        payload = next(handoff.glob("*.parquet"))
        checkpoint_sha = core.sha(payload)
        first = self.store.assets(tag)
        self.assertEqual(list(first), ["claim-0000.json"])
        with self.assertRaisesRegex(ValueError, "handoff"):
            asyncio.run(
                mapping.map_unit(
                    self.store,
                    self.cfg,
                    unit,
                    self.out / "missing",
                    predict,
                    handoff=self.out / "none",
                )
            )
        for fault in (
            "bytes",
            "source",
            "config",
            "row",
            "schema",
            "embedding",
            "tokens",
            "claim",
        ):
            with self.subTest(fault=fault):
                invalid = self.out / ("bad-" + fault)
                shutil.copytree(handoff, invalid)
                bad = invalid / payload.name
                receipt = json.loads((invalid / "pending.json").read_text())
                if fault == "bytes":
                    with bad.open("ab") as stream:
                        stream.write(b"corrupted")
                elif fault == "claim":
                    receipt["claim"]["sha256"] = "f" * 64
                else:
                    table = pq.read_table(bad)
                    metadata = dict(table.schema.metadata)
                    rows = table.to_pylist()
                    if fault in ("source", "config"):
                        key = "documents_sha256" if fault == "source" else "config_hash"
                        identity = json.loads(metadata[b"identity"])
                        metadata[b"identity"] = core.canonical(
                            dict(identity, **{key: "f" * 64})
                        ).encode()
                    elif fault == "row":
                        rows[0]["byte_start"] = 3
                    elif fault == "embedding":
                        rows[0]["embedding"] = bytes(1536)
                    elif fault == "tokens":
                        rows[0]["token_count"] = 0
                    table = pa.Table.from_pylist(
                        rows, schema=mapping.CHUNK_SCHEMA
                    ).replace_schema_metadata(metadata)
                    if fault == "schema":
                        table = table.drop(["language"])
                    pq.write_table(table, bad)
                    receipt["payload"] = core.asset(tag, bad)
                release.json_file(invalid, "pending.json", receipt)
                with self.assertRaises(ValueError):
                    asyncio.run(
                        mapping.map_unit(
                            self.store,
                            self.cfg,
                            unit,
                            self.out / ("read-" + fault),
                            predict,
                            handoff=invalid,
                        )
                    )
                self.assertEqual(self.store.assets(tag), first)
        recovered = self.out / "other-run"
        shutil.copytree(handoff, recovered)
        fresh_store = release.LocalStore(self.store.root)
        result = asyncio.run(
            mapping.map_unit(
                fresh_store,
                self.cfg,
                unit,
                self.out / "second",
                predict,
                handoff=recovered,
            )
        )
        self.assertEqual(calls, [["source"]])
        self.assertEqual(result["calibration"]["requests"], 1)
        inventory = fresh_store.assets(tag)
        self.assertEqual(inventory[payload.name]["sha256"], checkpoint_sha)
        self.assertEqual(
            {n: a for n, a in inventory.items() if n.startswith("claim-")}, first
        )

    def test_release_publish_reopens_bytes_after_403_and_429(self):
        import os

        with patch.dict(
            os.environ,
            GITHUB_REPOSITORY="owner/repo",
            GITHUB_SHA="a" * 40,
            GH_TOKEN="fixture",
        ):
            store = release.GitHubStore()
            store.releases["tag"] = {
                "uploadUrl": "https://uploads.github.com/repos/owner/repo/releases/42/assets{?name,label}",
                "apiUrl": "https://api.github.com/repos/owner/repo/releases/42",
                "isDraft": True,
            }
            store.cache["tag"] = {}
            store.gh = lambda *a, **kw: self.fail(
                "upload must expose HTTP rate-limit headers"
            )
            path = self.out / "checkpoint-0000.parquet"
            path.write_bytes(b"paid")
            calls = []

            def upload(url, **kwargs):
                calls.append(kwargs["content"].read())
                if len(calls) == 1:
                    return httpx.Response(
                        403,
                        headers={
                            "x-ratelimit-remaining": "0",
                            "x-ratelimit-reset": "101",
                        },
                    )
                if len(calls) == 2:
                    return httpx.Response(429, headers={"Retry-After": "12"})
                return httpx.Response(
                    201,
                    json={
                        "state": "uploaded",
                        "name": path.name,
                        "size": 4,
                        "digest": "sha256:" + core.sha(path),
                    },
                )

            with (
                patch("httpx.post", upload),
                patch("time.sleep") as sleep,
                patch("time.time", return_value=100),
            ):
                descriptor = store.put("tag", path)
            self.assertEqual(calls, [b"paid"] * 3)
            self.assertIn(12, [c.args[0] for c in sleep.call_args_list])
            self.assertTrue(any(c.args[0] >= 1 for c in sleep.call_args_list))
            self.assertEqual(store.assets("tag")[path.name], descriptor)
            store.cache["tag"] = {}
            with (
                patch(
                    "httpx.post",
                    return_value=httpx.Response(429, headers={"Retry-After": "10000"}),
                ),
                self.assertRaisesRegex(RuntimeError, "deadline"),
            ):
                store.put("tag", path)

    def test_local_dispatch_stops_before_reading_allocation(self):
        for cmd in ("map", "plan-map"):
            args = argparse.Namespace(
                command=cmd, model=self.cfg["model"], local_store=self.out
            )
            with self.assertRaisesRegex(ValueError, "GitHub"):
                cli.run(args, self.out)

    def test_reducer_shell_propagates_a_failed_command(self):
        import yaml

        workflow = yaml.safe_load(
            Path(".github/workflows/shard-vectorize-release.yml").read_text()
        )
        for job in ("census", "aggregate-wave", "catalog"):
            step = workflow["jobs"][job]["steps"][-1]
            shell = step.get(
                "shell", workflow.get("defaults", {}).get("run", {}).get("shell")
            )
            args = (
                ["bash", "-e", "-o", "pipefail", "-c"]
                if shell == "bash"
                else ["bash", "-e", "-c"]
            )
            cmd = step["run"].split(" | ")
            check = subprocess.run(
                [*args, "false" + (" | tee /dev/null" if len(cmd) > 1 else "")],
                check=False,
            )
            self.assertNotEqual(check.returncode, 0)

    def test_decoded_metadata_distinguishes_literal_escape_from_nul(self):
        row = {"judgment_id": "I/1", "full_text": "tekst", "info": {"a": [r"\u0000"]}}
        self.assertEqual(
            json.loads(prepare.document(row, self.src, 0)["metadata"])["info"],
            {"a": [r"\u0000"]},
        )
        for bad in [{"nested": ["a\0b"]}, {"x\0y": None}]:
            with self.assertRaisesRegex(ValueError, "NUL"):
                prepare.document(dict(row, info=bad), self.src, 0)

    def test_current_balance_excludes_only_verified_settled_units_from_exposure(self):
        e = {
            "budget_verified": True,
            "sku_verified": True,
            "project": "p",
            "location": "l",
            "config_hash": core.digest(self.cfg),
            "model": self.cfg["model"],
            "evidence_ref": "billing-01",
            "expires_on": "2027-01-01",
            "rpm": 100,
            "tpm": 10000,
            "eligible_credit_usd": "180",
            "embedding_budget_usd": "270",
            "online_usd_per_1000_characters": "0.000025",
        }
        units = [
            {"unit_id": uid, "input_characters": 4_000_000_000}
            for uid in ["done", "pending"]
        ]
        args = (self.cfg, units, e, "p", "l", dt.date(2026, 11, 30))
        self.assertEqual(budget.gate(*args, settled={"done"}), 240)
        with self.assertRaises(ValueError):
            budget.gate(*args, settled=set())
        with self.assertRaises(ValueError):
            budget.gate(
                self.cfg,
                units,
                dict(e, embedding_budget_usd="200"),
                "p",
                "l",
                dt.date(2026, 11, 30),
                settled={"done"},
            )

    def test_cutoff_after_backoff_blocks_second_http_request(self):
        for cutoff, model in [
            ("2026-12-01", self.cfg["model"]),
            ("2027-04-01", self.cfg["model"]),
        ]:
            day = dt.date.fromisoformat(cutoff)
            clock = [day - dt.timedelta(days=1)]
            requests = []

            def reply(req, requests=requests, clock=clock, day=day):
                requests.append(req)
                clock[0] = day
                return httpx.Response(429)

            async def run(model=model, cutoff=cutoff, clock=clock, reply=reply):
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(reply)
                ) as client:
                    predictor = vertex.Predictor(
                        self.cfg,
                        "proj",
                        "us-central1",
                        1e10,
                        1e10,
                        client,
                        lambda: "unit",
                        authorize=lambda: budget.check_cutoff(
                            model,
                            "2026-12-01" if cutoff == "2026-12-01" else "2028-01-01",
                            clock[0],
                        ),
                    )
                    with self.assertRaises(ValueError):
                        await predictor.predict(["text"], lambda _: None)

            asyncio.run(run())
            self.assertEqual(len(requests), 1)

    def test_sizing_requires_safe_recorded_integer_and_slices_preserve_prior_claims(
        self,
    ):
        pilot = [
            {
                "chunks": 100,
                "elapsed_seconds": 100,
                "calibration": {"prediction_seconds": 100},
            }
        ]
        with self.assertRaises(ValueError):
            cli.slice_size(pilot, {}, 1000)
        with self.assertRaises(ValueError):
            cli.slice_size(
                pilot, {"target_minutes": 35, "max_chunks_per_job": 10000}, 10000
            )
        self.assertEqual(
            cli.slice_size(pilot, {"target_minutes": 25, "max_chunks_per_job": 2}, 5), 2
        )
        p = self.out / "test.parquet"
        pq.write_table(
            pa.Table.from_pylist([{"judgment_id": "I/1", "full_text": "x" * 8000}]), p
        )
        src = dict(self.src, size=p.stat().st_size, lfs_sha256=core.sha(p))
        report = cli.prepare_one(self.store, self.cfg, src, self.out / "prepared", p)
        (u,) = report["units"]
        charged = []

        async def predict(texts, allow_retry):
            charged.extend(texts)
            return [(b"\x00\x3c" + bytes(1534), 1)] * len(texts)

        results = [
            asyncio.run(
                mapping.map_unit(
                    self.store,
                    self.cfg,
                    u,
                    self.out / f"pass{i}",
                    predict,
                    slice_chunks=limit,
                )
            )
            for i, limit in enumerate((2, 1, 2))
        ]
        self.assertEqual(
            [r.get("status", "complete") for r in results],
            ["partial", "partial", "complete"],
        )
        self.assertEqual(len(charged), u["chunks"])
        self.assertEqual(results[-1]["input_unit_hash"], core.digest(u))
        self.assertTrue(
            self.store.sealed(core.release_tag("map", self.cfg, u["unit_id"]))
        )

    def test_git_inventory_keeps_good_assets_and_debits_ambiguous_claim_before_repair(
        self,
    ):
        import os
        from types import SimpleNamespace

        with patch.dict(os.environ, GITHUB_REPOSITORY="test/repo", GITHUB_SHA="a" * 40):
            gh = release.GitHubStore()
        tag = core.release_tag("map", self.cfg, "court-test-0000")
        gh.releases[tag] = {
            "apiUrl": "https://api.github.com/repos/test/repo/releases/42",
            "isDraft": True,
        }
        valid = {
            "state": "uploaded",
            "digest": "sha256:" + "a" * 64,
            "name": "checkpoint-0000.parquet",
            "size": 123,
            "id": 100,
        }
        pending = {
            "state": "starter",
            "digest": None,
            "name": "claim-0001.json",
            "size": 0,
            "id": 102,
        }
        parent = dict(valid, id=101, name="claim-0000.json")
        rows = [valid, parent, pending]
        gh.gh = lambda *args, **kw: SimpleNamespace(
            stdout="\n".join(json.dumps(x) for x in rows)
        )
        self.assertEqual(
            set(gh.assets(tag)), {"claim-0000.json", "checkpoint-0000.parquet"}
        )
        with self.assertRaisesRegex(ValueError, "repair"):
            gh.require_clean(tag)
        recorded = {}

        def existing(desc, out):
            return release.json_file(out, desc["name"], {"total": 70})

        def save(tag, path, exclusive=False):
            recorded[path.name] = json.loads(path.read_text())

        def delete(t, name, asset_id):
            self.assertIn("reconciled-claim-0001.json", recorded)
            self.assertEqual((name, asset_id), ("claim-0001.json", 102))
            pending["state"] = "deleted"

        with (
            patch.object(gh, "get", existing),
            patch.object(gh, "put", save),
            patch.object(gh, "remove_starter", delete),
        ):
            cli.repair_upload(
                gh,
                self.cfg,
                tag,
                "claim-0001.json",
                102,
                self.out,
                unit={"unit_id": "court-test-0000", "input_characters": 100},
            )
        self.assertEqual(recorded["reconciled-claim-0001.json"]["total"], 120)
        self.assertEqual(pending["state"], "deleted")
        release_data = self.out / "g"
        store = release.LocalStore(release_data)
        store.put(
            "ledger", release.json_file(self.out, "claim-0000.json", {"total": 70})
        )
        store.put(
            "ledger",
            release.json_file(
                self.out,
                "reconciled-claim-0001.json",
                recorded["reconciled-claim-0001.json"],
            ),
        )
        with self.assertRaises(ValueError):
            mapping.reserve(store, "ledger", self.out, 0, 1, 120)

    def test_repair_refuses_uploaded_asset_and_stale_starter_id(self):
        import os
        from types import SimpleNamespace

        with patch.dict(os.environ, GITHUB_REPOSITORY="test/repo", GITHUB_SHA="a" * 40):
            g = release.GitHubStore()
        tag = core.release_tag("prepare", self.cfg, "court-test")
        g.releases[tag] = {
            "apiUrl": "https://api.github.com/repos/test/repo/releases/7",
            "isDraft": True,
        }
        starter = {
            "state": "starter",
            "digest": None,
            "name": "x.parquet",
            "size": 0,
            "id": 4,
        }

        def gh(*args, **kw):
            if "DELETE" in args:
                self.fail("valid or mismatched asset must survive")
            return SimpleNamespace(stdout=json.dumps(starter))

        g.gh = gh
        with self.assertRaises(ValueError):
            g.remove_starter(tag, "x.parquet", 3)
        starter.update(state="uploaded", digest="sha256:" + "b" * 64)
        with self.assertRaises(ValueError):
            g.remove_starter(tag, "x.parquet", 4)

    def test_settled_wave_requires_complete_immutable_catalog_at_billing_digest(self):
        u = {
            "unit_id": "court-0000",
            "input_characters": 2,
            "assets": {"documents": {}},
            "config_hash": core.digest(self.cfg),
        }
        u.update(dict.fromkeys((k for k in core.COUNTERS if k not in u), 1))
        data = dict(
            u,
            config=self.cfg,
            input_unit_hash=core.digest(u),
            assets={"documents": {}, "chunks": {}},
        )
        tag = core.release_tag("wave-0000", self.cfg)
        catalog = cli.checked_catalog([u], [data], self.cfg)
        d = cli.publish(self.store, tag, "catalog.json", catalog, self.out)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            cli.settled_units(
                self.store,
                self.cfg,
                [u],
                {"settled_catalogs": {"wave-0000": "0" * 64}},
                self.out,
            )
        self.assertEqual(
            cli.settled_units(
                self.store,
                self.cfg,
                [u],
                {"settled_catalogs": {"wave-0000": d["sha256"]}},
                self.out,
            ),
            {u["unit_id"]},
        )
        with self.assertRaises(ValueError):
            cli.settled_units(
                self.store,
                self.cfg,
                [u],
                {"settled_catalogs": {"map-court-0000": "0" * 64}},
                self.out,
            )

    def test_repair_dispatch_is_serialized_with_map_and_cannot_run_paid_plan(self):
        import yaml

        f = yaml.safe_load(
            Path(".github/workflows/shard-vectorize-release.yml").read_text()
        )
        trigger = f.get("on", f.get(True))
        phases = trigger["workflow_dispatch"]["inputs"]["phase"]["options"]
        self.assertIn("repair-upload", phases)
        self.assertIn("repair-upload", f["jobs"]["plan"]["if"])
        job = f["jobs"]["repair-upload"]
        self.assertNotIn("id-token", job["permissions"])
        self.assertEqual(f["concurrency"]["group"], "juddges-corpus-production")

    def test_free_repair_removes_only_matching_starter_then_keeps_confirmed_asset(self):
        import os
        from types import SimpleNamespace

        with patch.dict(os.environ, GITHUB_REPOSITORY="test/repo", GITHUB_SHA="a" * 40):
            g = release.GitHubStore()
        tag = core.release_tag("prepare", self.cfg, "court-test")
        g.releases[tag] = {
            "apiUrl": "https://api.github.com/repos/test/repo/releases/7",
            "isDraft": True,
        }
        assets = [
            {
                "name": "bad.parquet",
                "state": "starter",
                "digest": None,
                "size": 0,
                "id": 91,
            },
            {
                "name": "good.parquet",
                "state": "uploaded",
                "digest": "sha256:" + "b" * 64,
                "size": 80,
                "id": 92,
            },
        ]

        def gh(*args, **kw):
            if "DELETE" in args:
                self.assertEqual(args[-1], "repos/test/repo/releases/assets/91")
                assets.pop(0)
            return SimpleNamespace(stdout="\n".join(json.dumps(x) for x in assets))

        g.gh = gh
        cli.repair_upload(g, self.cfg, tag, "bad.parquet", 91, self.out)
        g.require_clean(tag)
        self.assertEqual(set(g.assets(tag)), {"good.parquet"})

    def test_bound_lifetime_ceiling_and_rate_survive_new_authorization(self):
        e = {
            "embedding_budget_usd": "160",
            "online_usd_per_1000_characters": "0.000025",
        }
        cli.bind_limits(self.store, self.cfg, e, self.out)
        cli.bind_limits(
            self.store, self.cfg, dict(e, embedding_budget_usd="80"), self.out
        )
        for changed in [
            dict(e, embedding_budget_usd="270"),
            dict(e, online_usd_per_1000_characters="0.000026"),
        ]:
            with self.assertRaises(ValueError):
                cli.bind_limits(self.store, self.cfg, changed, self.out)

    def test_ten_slices_fetch_checkpoint_payloads_only_during_final_assembly(self):
        texts = [f"Judgment number {i:02d}" for i in range(20)]
        src = self.out / "twenty.parquet"
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {"judgment_id": f"II/{i}", "full_text": text}
                    for i, text in enumerate(texts)
                ]
            ),
            src,
        )
        source = dict(
            self.src,
            rows=20,
            selected_rows=20,
            size=src.stat().st_size,
            lfs_sha256=core.sha(src),
        )
        report = cli.prepare_one(
            self.store, self.cfg, source, self.out / "prepared", src
        )
        (unit,) = report["units"]
        vectors = [bytes(2 * i) + b"\x00\x3c" + bytes(1534 - 2 * i) for i in range(20)]
        predicted = []

        async def predict(batch, _retry):
            predicted.extend(batch)
            return [(vectors[texts.index(text)], 1) for text in batch]

        real_get = self.store.get
        downloads = []

        def counted_get(descriptor, directory):
            if descriptor["name"].startswith(("checkpoint-", "part-")):
                downloads.append(descriptor["name"])
            return real_get(descriptor, directory)

        deltas = []
        with patch.object(self.store, "get", counted_get):
            for i in range(10):
                before = len(downloads)
                result = asyncio.run(
                    mapping.map_unit(
                        self.store,
                        self.cfg,
                        unit,
                        self.out / f"pass{i}",
                        predict,
                        slice_chunks=2,
                    )
                )
                deltas.append(len(downloads) - before)
                if i < 9:
                    self.assertEqual(result["status"], "partial")
        self.assertEqual(deltas, [0] * 9 + [10])
        self.assertEqual(len(set(downloads)), 10)
        self.assertEqual(predicted, texts)
        self.assertEqual((result["chunks"], result["token_count"]), (20, 20))
        path = real_get(result["assets"]["chunks"], self.out / "check")
        self.assertEqual(core.sha(path), result["assets"]["chunks"]["sha256"])
        table = pq.read_table(path)
        self.assertEqual(table.column("chunk_text").to_pylist(), texts)
        self.assertEqual(table.column("embedding").to_pylist(), vectors)
