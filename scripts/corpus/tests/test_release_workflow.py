"""Execute the offline CLI through its public entrypoint, and exercise deployment boundaries."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.corpus import cli, core, mapping, release


class DeploymentTest(unittest.TestCase):
    def test_operator_cli_runs_without_cloud_credentials_and_catches_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "fixture.parquet"
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        {
                            "judgment_id": "II A/23",
                            "full_text": "Zażółć 😀",
                            "court_name": "NSA",
                            "docket_number": "I",
                        }
                    ]
                ),
                src,
            )
            spec = root / "src.json"
            spec.write_text(
                json.dumps(
                    {
                        "key": "fixture",
                        "dataset": "unified",
                        "dataset_id": "Test/ds",
                        "config": "pl-nsa",
                        "revision": "0" * 40,
                        "split": "train",
                        "path": "fixture.parquet",
                        "size": src.stat().st_size,
                        "rows": 1,
                        "selection": {},
                        "selected_rows": 1,
                        "lfs_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                    }
                )
            )
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("GH_", "GITHUB_", "GCP_", "GOOGLE_"))
            }
            cmd = [
                sys.executable,
                "-m",
                "scripts.corpus.cli",
                "--local-store",
                str(root / "releases"),
                "prepare-local",
                "--source-spec",
                str(spec),
                "--file",
                str(src),
            ]
            for _ in range(2):
                result = subprocess.run(
                    cmd, env=env, check=True, capture_output=True, text=True
                )
                self.assertEqual(json.loads(result.stdout)["text_characters"], 8)
            (parquet,) = (root / "releases").glob("*/*.parquet")
            parquet.write_bytes(b"bad")
            self.assertNotEqual(
                subprocess.run(
                    cmd, env=env, capture_output=True, check=False
                ).returncode,
                0,
            )

    def test_full_wave_rejects_unverified_pilot_evidence(self):
        # Reusing evidence for an earlier pilot is a genuine deployment failure.
        self.assertTrue(hasattr(cli, "verify_pilot_evidence"), "binding API is missing")
        good = {
            "pilot_sha256": "a" * 64,
            "ui_smoke_passed": True,
            "evidence_ref": "ops/run/123",
        }
        cli.verify_pilot_evidence(good, "a" * 64)
        for bad in [
            dict(good, pilot_sha256="b" * 64),
            dict(good, ui_smoke_passed=False),
            {},
        ]:
            with self.assertRaises(ValueError):
                cli.verify_pilot_evidence(bad, "a" * 64)

    def test_profile_rejects_accidental_second_spending_account_in_one_run(self):
        self.assertTrue(
            hasattr(cli, "bind_project"), "persistent project binding missing"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = core.configuration()
            store = release.LocalStore(root / "releases")
            cli.bind_project(store, cfg, "first", "us-east1", root)
            cli.bind_project(store, cfg, "first", "us-east1", root)
            with self.assertRaises(ValueError):
                cli.bind_project(store, cfg, "second", "us-east1", root)

    def test_seal_idempotence_verifies_native_digest_of_every_resume(self):
        self.assertTrue(
            hasattr(release.LocalStore, "verify_receipt"), "receipt validation missing"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = release.LocalStore(root / "releases")
            data = {"unit_id": "x"}
            store.put("tag", release.json_file(root, "manifest.json", data))
            store.seal("tag")
            store.verify_receipt("tag", data, root)
            with self.assertRaises(ValueError):
                store.verify_receipt("tag", {"unit_id": "different"}, root)

    def test_retry_after_attempt_exposes_durable_request_measurement(self):
        self.assertTrue(
            hasattr(mapping, "throughput"), "pilot calibration calculation missing"
        )
        metric = mapping.throughput(10, 20, 500, 5, 1, 2.0)
        self.assertEqual(metric["documents_per_second"], 5)
        self.assertEqual(metric["chunks_per_second"], 10)
        self.assertEqual(metric["rpm"], 150)
        self.assertEqual(metric["tpm"], 15000)

    def test_budget_reserves_chat_credit_and_requires_verified_regional_tariff(self):
        import datetime as dt

        from scripts.corpus import budget

        cfg = core.configuration()
        ev = {
            "budget_verified": True,
            "sku_verified": True,
            "evidence_ref": "billing/receipt",
            "expires_on": "2026-12-30",
            "project": "p",
            "location": "l",
            "config_hash": core.digest(cfg),
            "model": cfg["model"],
            "rpm": 100,
            "tpm": 10000,
            "eligible_credit_usd": "31",
            "embedding_budget_usd": "270",
            "online_usd_per_1000_characters": "0.000025",
        }
        with self.assertRaises(ValueError):
            budget.gate(
                cfg,
                [{"input_characters": 40_000_000}],
                ev,
                "p",
                "l",
                dt.date(2026, 11, 30),
            )
        del ev["online_usd_per_1000_characters"]
        with self.assertRaises(ValueError):
            budget.gate(
                cfg, [{"input_characters": 1}], ev, "p", "l", dt.date(2026, 11, 30)
            )

    def test_bulk_load_uses_same_named_environment_as_stack_deployment(self):
        import yaml

        workflows = Path(".github/workflows")
        build = yaml.safe_load((workflows / "build-push-deploy.yml").read_text())
        load = yaml.safe_load((workflows / "bulk-load-synology.yml").read_text())
        assert (
            load["jobs"]["load"].get("environment")
            == build["jobs"]["deploy"]["environment"]
            == "synology"
        )

    def test_handoff_workflow_selects_the_exact_attempt_and_cuts_off_late_map(self):
        import yaml

        wf = yaml.safe_load(
            Path(".github/workflows/shard-vectorize-release.yml").read_text()
        )
        map_job = wf["jobs"]["map"]
        steps = map_job["steps"]
        self.assertLess(map_job["timeout-minutes"], 60)
        self.assertIn("40*60", steps[0]["run"])
        handoff = next(s for s in steps if s.get("id") == "handoff")
        self.assertIn("always()", handoff["if"])
        self.assertIn("github.run_attempt", handoff["with"]["name"])
        self.assertEqual(handoff["with"]["path"], "corpus-handoff/")
        download = next(
            s
            for s in steps
            if s.get("uses", "").startswith("actions/download-artifact")
        )
        self.assertIn("inputs.recovery_run_id", download["with"]["run-id"])
        self.assertIn("inputs.recovery_attempt", download["with"]["name"])
        self.assertEqual(download["with"]["path"], "corpus-handoff")
        command = next(s["run"] for s in steps if "remaining=$((" in s.get("run", ""))
        expired = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", command],
            env=dict(os.environ, CORPUS_MAP_DEADLINE="1"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(expired.returncode, 0)
        self.assertIn("before prediction", expired.stderr)

    def test_recovery_discovers_only_live_artifacts_from_same_workflow_commit(self):
        import yaml

        workflow = yaml.safe_load(
            Path(".github/workflows/shard-vectorize-release.yml").read_text()
        )
        gate = next(
            s["run"]
            for s in workflow["jobs"]["plan"]["steps"]
            if s.get("id") == "recovery"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "output"
            gh = root / "gh"
            gh.write_text(
                '#!/bin/sh\ncase "$*" in\n'
                '*attempts/3) printf "%s" "$ATTEMPT";;\n'
                '*artifacts*) printf "%s" "$ARTIFACTS";;\n'
                "*) exit 2;;\nesac\n"
            )
            gh.chmod(0o700)
            attempt = {
                "head_sha": "a" * 40,
                "event": "workflow_dispatch",
                "head_repository": {"full_name": "test/repo"},
                "path": ".github/workflows/shard-vectorize-release.yml@main",
            }
            env = dict(
                os.environ,
                PATH=tmp + os.pathsep + os.environ["PATH"],
                SOURCE_RUN="42",
                SOURCE_ATTEMPT="3",
                GITHUB_OUTPUT=str(output),
                GITHUB_REPOSITORY="test/repo",
                GITHUB_SHA=attempt["head_sha"],
                ARTIFACTS=json.dumps(
                    {
                        "artifacts": [
                            {"name": "paid-3-nsa-abc", "expired": False},
                            {"name": "paid-3-nsa-def", "expired": True},
                            {"name": "paid-2-nsa-zzz", "expired": False},
                        ]
                    }
                ),
            )
            command = ["bash", "-euo", "pipefail", "-c", gate]
            subprocess.run(
                command, env=dict(env, ATTEMPT=json.dumps(attempt)), check=True
            )
            self.assertEqual(output.read_text().strip(), 'units=["nsa-abc"]')
            for change in (
                {"head_sha": "b" * 40},
                {"event": "pull_request"},
                {"path": ".github/workflows/other.yml"},
            ):
                result = subprocess.run(
                    command,
                    env=dict(env, ATTEMPT=json.dumps(dict(attempt, **change))),
                    check=False,
                )
                self.assertNotEqual(result.returncode, 0)
