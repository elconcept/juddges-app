import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import seed
import runtime
import test_seed
from test_seed import CONTROL, PG_IMAGE, MEILI_IMAGE


class RuntimeTests(unittest.TestCase):
    pack = test_seed.SeedTests.pack
    restore = test_seed.SeedTests.restore

    def setUp(self):
        test_seed.SeedTests.setUp(self)
        self.pack()
        self.restore()
        self.envfile = self.root / "local.env"
        self.values = {name: name + "_" + "x" * 48 for name in runtime.SECRET_NAMES}
        self.envfile.write_text("\n".join(name + "=" + value for name, value in self.values.items()) + "\n")
        self.envfile.chmod(0o600)

    def activate(self):
        return runtime.activate(self.dest, self.manifest_sha, self.envfile, PG_IMAGE, MEILI_IMAGE)

    def test_only_successful_both_runtime_phases_can_record_ready(self):
        seen = []

        def phase(*args, **kwargs):
            seen.append(seed.read_json(self.dest / "restore-state.json")["phase"])

        with patch.object(runtime, "read_control", return_value=CONTROL), \
             patch.object(runtime, "bootstrap_postgres", side_effect=phase), \
             patch.object(runtime, "import_meili", side_effect=phase):
            result = self.activate()
        self.assertEqual(["bootstrapping", "bootstrapping"], seen)
        self.assertEqual("ready", result["phase"])
        self.assertFalse((self.dest / "activation.lock").exists())
        with self.assertRaises(seed.SeedError):
            self.activate()

    def test_runtime_failure_leaves_explicit_failure_and_cannot_be_retried_in_place(self):
        phases = {"bootstrap_postgres": "PostgreSQL bootstrap", "import_meili": "Meili native import"}
        secret = self.values["POSTGRES_PASSWORD"]
        for failing, phase in phases.items():
            seed.set_state(self.dest, "restored", self.manifest_sha)
            with self.subTest(failing=failing), patch.object(runtime, "read_control", return_value=CONTROL), \
                 patch.object(runtime, "bootstrap_postgres") as pg, patch.object(runtime, "import_meili") as meili:
                (pg if failing == "bootstrap_postgres" else meili).side_effect = seed.SeedError("fixture output " + secret)
                with self.assertRaises(seed.SeedError) as caught:
                    self.activate()
                self.assertIn("during " + phase, str(caught.exception))
                self.assertNotIn("fixture output", str(caught.exception))
                self.assertNotIn(secret, str(caught.exception))
            self.assertEqual("failed", seed.read_json(self.dest / "restore-state.json")["phase"])
            with self.assertRaises(seed.SeedError):
                self.activate()

    def test_changed_control_manifest_or_nonempty_meili_blocks_all_runtime_writes(self):
        (self.dest / "postgres/global/pg_control").write_bytes(b"changed")
        with patch.object(runtime, "bootstrap_postgres") as pg, self.assertRaises(seed.SeedError):
            self.activate()
        pg.assert_not_called()
        self.assertEqual("restored", seed.read_json(self.dest / "restore-state.json")["phase"])

    def test_private_credential_file_and_complete_distinct_passwords_required(self):
        self.envfile.chmod(0o644)
        with self.assertRaises(seed.SeedError):
            runtime.read_credentials(self.envfile)
        self.envfile.chmod(0o600)
        self.envfile.write_text("POSTGRES_PASSWORD=short\n")
        with self.assertRaises(seed.SeedError):
            runtime.read_credentials(self.envfile)

    def test_bootstrap_passes_passwords_in_environment_never_arguments_or_sql(self):
        calls = []

        def runner(args, **kwargs):
            calls.append((args, kwargs))
            return "linux/amd64\n" if args[1:3] == ["image", "inspect"] else ""

        manifest = seed.read_json(self.manifest)
        with patch.object(runtime, "run_command", side_effect=runner):
            runtime.bootstrap_postgres(self.dest, manifest, self.values)
        docker_run = [call for call in calls if call[0][1] == "run"][0]
        args, kwargs = docker_run
        self.assertEqual("none", args[args.index("--network") + 1])
        self.assertIn("--pull=never", args)
        self.assertIn("--read-only", args)
        self.assertNotIn("-p", args)
        self.assertNotIn("--publish", args)
        self.assertIn(PG_IMAGE, args)
        self.assertIn("OFFSITE_LEDGER_JSON", args)
        self.assertEqual(self.values["POSTGRES_PASSWORD"], kwargs["env"]["POSTGRES_PASSWORD"])
        for secret in self.values.values():
            self.assertNotIn(secret, " ".join(args))
            self.assertNotIn(secret, kwargs["input_text"])
        self.assertIn("ALTER ROLE", kwargs["input_text"])
        self.assertNotIn("CREATE INDEX", kwargs["input_text"])

    def test_command_error_does_not_echo_output_or_credentials(self):
        secret = self.values["MEILI_MASTER_KEY"]
        result = subprocess.CompletedProcess(["docker"], 1, secret, secret)
        with patch.object(runtime.subprocess, "run", return_value=result):
            with self.assertRaises(seed.SeedError) as caught:
                runtime.run_command(["docker", "example"], env={"MEILI_MASTER_KEY": secret})
        self.assertNotIn(secret, str(caught.exception))

    def test_read_control_rejects_wrong_image_architecture(self):
        with patch.object(runtime, "run_command", return_value="linux/arm64\n"), self.assertRaises(seed.SeedError):
            runtime.read_control(self.pg, PG_IMAGE)

    def test_read_control_uses_actual_exact_image_report(self):
        report = ("Database system identifier:           1234567890123456789\n"
                  "Database cluster state:               shut down\n"
                  "Catalog version number:               202307071\n"
                  "Data page checksum version:           1\n")
        with patch.object(runtime, "run_command", side_effect=["linux/amd64\n", report]) as command:
            self.assertEqual(CONTROL, runtime.read_control(self.pg, PG_IMAGE))
        args = command.call_args.args[0]
        self.assertIn(PG_IMAGE, args)
        self.assertIn("pg_controldata", args)
        self.assertIn("--pull=never", args)
        self.assertEqual("none", args[args.index("--network") + 1])

    def test_an_activation_completed_during_preflight_cannot_be_overwritten(self):
        original_open = os.open

        def interleaved_open(path, flags, *args, **kwargs):
            if str(path).endswith("activation.lock"):
                seed.set_state(self.dest, "ready", self.manifest_sha)
            return original_open(path, flags, *args, **kwargs)

        with patch.object(runtime, "read_control", return_value=CONTROL), \
             patch.object(runtime.os, "open", side_effect=interleaved_open), \
             patch.object(runtime, "bootstrap_postgres") as pg, patch.object(runtime, "import_meili"):
            with self.assertRaises(seed.SeedError):
                self.activate()
        pg.assert_not_called()
        self.assertEqual("ready", seed.read_json(self.dest / "restore-state.json")["phase"])

    def test_native_import_commands_never_build_indexes_publish_ports_or_put_key_in_argv(self):
        calls = []
        states = iter([{"Running": True, "OOMKilled": False},
                       {"Running": False, "OOMKilled": False, "ExitCode": 143}])
        manifest = seed.read_json(self.manifest)

        def command(args, **kwargs):
            calls.append((args, kwargs))
            if args[1:3] == ["image", "inspect"]:
                return "linux/amd64\n"
            if args[1] == "run":
                (self.dest / "meili/data.ms").mkdir()
                return "fixture-container-id"
            if args[1] == "inspect":
                return json.dumps(next(states))
            if args[1] == "exec":
                request = kwargs.get("input_text", "")
                if "/health" in " ".join(args):
                    return '{"status":"available"}'
                if "/version" in request:
                    return '{"pkgVersion":"1.49.0"}'
                if "/settings" in request:
                    return json.dumps(self.meili["settings"])
                if "/stats" in request:
                    return '{"numberOfDocuments":3,"isIndexing":false}'
                if "/tasks?" in request:
                    return '{"total":0}'
            return ""

        with patch.object(runtime, "run_command", side_effect=command):
            runtime.import_meili(self.dest, manifest, self.values, timeout=1)
        args, kwargs = [call for call in calls if call[0][1] == "run"][0]
        self.assertIn("--init", args)
        self.assertIn("--import-snapshot", args)
        self.assertNotIn("--import-dump", args)
        self.assertNotIn("--ignore-snapshot-if-db-exists", args)
        self.assertNotIn("--publish", args)
        self.assertEqual("none", args[args.index("--network") + 1])
        self.assertEqual(self.values["MEILI_MASTER_KEY"], kwargs["env"]["MEILI_MASTER_KEY"])
        for args, kwargs in calls:
            self.assertNotIn(self.values["MEILI_MASTER_KEY"], " ".join(args))
            self.assertNotIn("PATCH", " ".join(args))
        self.assertTrue(any(args[1] == "stop" for args, _ in calls))
        self.assertTrue(any(args[1] == "rm" for args, _ in calls))


if __name__ == "__main__":
    unittest.main()
