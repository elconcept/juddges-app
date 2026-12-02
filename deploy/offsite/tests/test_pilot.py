import contextlib
import copy
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pilot
import seed


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.images = {name: "ghcr.io/example/" + name + "@sha256:" + str(i) * 64
                       for i, name in enumerate(pilot.COMPONENTS, 1)}
        self.manifest = {"source_sha": "a" * 40, "source_repository": "elconcept/juddges-app", "images": self.images}
        self.overrides = {"services": {name: {"image": self.images[component]}
                                      for name, component in pilot.SERVICE_IMAGES.items()}}

    def test_exact_image_manifest_and_overrides_must_agree(self):
        self.assertEqual(self.images, pilot.validate_images(self.manifest, self.overrides, "a" * 40))
        bad = copy.deepcopy(self.overrides)
        bad["services"]["migrate"]["image"] = "ghcr.io/example/postgres:latest"
        with self.assertRaises(seed.SeedError):
            pilot.validate_images(self.manifest, bad, "a" * 40)
        with self.assertRaises(seed.SeedError):
            pilot.validate_images(self.manifest, self.overrides, "b" * 40)

    def test_pilot_override_keeps_builder_services_on_internal_networks(self):
        override = pilot.loopback_override(Path("/runner/new-work"))
        self.assertEqual({"juddges-postgres", "meilisearch"}, set(override["services"]))
        for service in override["services"].values():
            self.assertNotIn("ports", service)
        self.assertTrue(override["networks"]["private"]["internal"])
        self.assertIn("--data-checksums", override["services"]["juddges-postgres"]["environment"]["POSTGRES_INITDB_ARGS"])

    def test_pilot_sets_both_postgres_ids_on_the_empty_mount_before_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work, report = root / "work", root / "report.json"
            manifest, overrides = root / "images.json", root / "overrides.json"
            seed.write_json(manifest, self.manifest)
            seed.write_json(overrides, self.overrides)
            real_run = pilot.Commands.run

            def at_command_boundary(commands, args, **kwargs):
                if args[0] == "git":
                    return self.manifest["source_sha"]
                if args[0] == sys.executable:
                    return real_run(commands, args, **kwargs)
                if args[:2] == ["docker", "run"]:
                    self.assertIn(self.images["postgres"], args)
                    self.assertIn("--pull=never", args)
                    return "1234\n2345\n"
                if "up" in args:
                    pgdata = work / "builder/pg"
                    self.assertEqual([], list(pgdata.iterdir()))
                    chown.assert_any_call(pgdata, 1234, 2345, follow_symlinks=False)
                    raise seed.SeedError("fixture stack reached startup with the expected PostgreSQL owner")
                return ""

            env = {"GITHUB_ACTIONS": "true", "RUNNER_ENVIRONMENT": "github-hosted"}
            with (patch.dict(os.environ, env), patch.object(os, "geteuid", return_value=0),
                  patch.object(os, "chown") as chown,
                  patch.object(pilot.Commands, "run", autospec=True, side_effect=at_command_boundary),
                  self.assertRaisesRegex(seed.SeedError, "inspect the sanitized report")):
                pilot.run_pilot(work, manifest, overrides, self.manifest["source_sha"], report)
            self.assertEqual("fixture stack reached startup with the expected PostgreSQL owner",
                             seed.read_json(report)["error"])

    def test_loopback_listener_forwards_both_directions_and_closes(self):
        with socket.socket() as upstream:
            upstream.bind(("127.0.0.1", 0))
            upstream.listen()
            upstream.settimeout(2)
            with pilot.loopback_listener(upstream.getsockname()) as endpoint:
                self.assertEqual("127.0.0.1", endpoint[0])
                with socket.create_connection(endpoint, timeout=2) as client, upstream.accept()[0] as server:
                    server.settimeout(2)
                    client.sendall(b"synthetic request")
                    client.shutdown(socket.SHUT_WR)
                    with server.makefile("rb") as incoming:
                        self.assertEqual(b"synthetic request", incoming.read())
                    server.sendall(b"synthetic response")
                    server.shutdown(socket.SHUT_WR)
                    with client.makefile("rb") as response:
                        self.assertEqual(b"synthetic response", response.read())
            with self.assertRaises(ConnectionRefusedError):
                socket.create_connection(endpoint, timeout=2).close()

    def test_loopback_listener_closes_active_sockets_on_exit(self):
        with socket.socket() as upstream, contextlib.ExitStack() as sockets:
            upstream.bind(("127.0.0.1", 0))
            upstream.listen()
            upstream.settimeout(2)
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"), pilot.loopback_listener(upstream.getsockname()) as endpoint:
                client = sockets.enter_context(socket.create_connection(endpoint, timeout=2))
                server = sockets.enter_context(upstream.accept()[0])
                server.settimeout(2)
                client.sendall(b"!")
                self.assertEqual(b"!", server.recv(1))
                raise RuntimeError("synthetic failure")
            self.assertEqual(b"", client.recv(1))
            self.assertEqual(b"", server.recv(1))

    def test_builder_target_selects_only_its_projects_private_network(self):
        container = "b" * 64
        commands = Mock(spec=pilot.Commands)
        commands.run.side_effect = [container + "\n", json.dumps({
            "pilot_private": {"IPAddress": "172.17.0.4"},
            "pilot-tunnel": {"IPAddress": "172.18.0.2"},
        })]
        compose = ["docker", "compose", "-p", "pilot"]
        self.assertEqual("172.17.0.4", pilot.builder_address(commands, compose, "pilot", "juddges-postgres"))
        self.assertEqual([
            call(compose + ["ps", "--quiet", "--no-trunc", "juddges-postgres"]),
            call(["docker", "inspect", "--type", "container", "--format", "{{json .NetworkSettings.Networks}}", container]),
        ], commands.run.call_args_list)

    def test_failed_real_command_redacts_registered_disposable_secrets(self):
        runner = pilot.Commands()
        secret = "generated-test-password-not-real-" + "x" * 32
        runner.secrets.add(secret)
        result = subprocess.CompletedProcess(["docker"], 1, "", "psql: ERROR password '" + secret + "'")
        with patch.object(pilot.subprocess, "run", return_value=result):
            with self.assertRaises(seed.SeedError) as caught:
                runner.run(["docker", "example"])
        self.assertNotIn(secret, str(caught.exception))
        self.assertIn("[redacted]", str(caught.exception))

    def test_restored_meili_query_starts_with_a_signal_forwarding_init(self):
        commands = Mock(spec=pilot.Commands)
        states = [{"Running": True}, {"Running": False, "OOMKilled": False, "ExitCode": 143}]
        responses = [{"status": "available"}, {"hits": [
            {"source_id": "fixture", "metadata": {"synthetic": True, "marker": "synalpha"}},
        ]}]
        with (patch.object(pilot.runtime, "container_state", side_effect=states),
              patch.object(pilot.runtime, "meili_json", side_effect=responses)):
            hits = pilot.restored_meili_query(commands, Path("/runner/restore"), self.images["meilisearch"],
                                             "disposable-synthetic-key", "fixture-query")
        self.assertEqual(["fixture"], hits)
        run_args = commands.run.call_args_list[0].args[0]
        self.assertIn("--init", run_args)

    @unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("pyarrow", "psycopg", "pytest")),
                         "hosted pilot fixture dependencies are installed separately")
    def test_real_localstore_fixture_is_two_synthetic_documents_with_fixed_vectors(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store, catalog, raw = pilot.synthetic_fixture(root)
            self.assertEqual(2, raw["documents"])
            self.assertEqual(2, raw["chunks"])
            self.assertEqual(raw, catalog.data)
            markers = set()
            for unit in raw["units"]:
                asset = unit["assets"]["documents"]
                path = store.root / asset["tag"] / asset["name"]
                row = pq.read_table(path).to_pylist()[0]
                self.assertTrue(row["full_text"].startswith("SYNTHETIC OFFSITE FIXTURE"))
                meta = json.loads(row["metadata"])
                self.assertIs(meta["synthetic"], True)
                markers.add(meta["marker"])
            self.assertEqual({"synalpha", "synbeta"}, markers)


if __name__ == "__main__":
    unittest.main()
