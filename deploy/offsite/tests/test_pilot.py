import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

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

    def test_pilot_override_exposes_only_random_loopback_database_ports(self):
        override = pilot.loopback_override(Path("/runner/new-work"))
        self.assertEqual({"juddges-postgres", "meilisearch"}, set(override["services"]))
        self.assertEqual(["127.0.0.1::5432"], override["services"]["juddges-postgres"]["ports"])
        self.assertEqual(["127.0.0.1::7700"], override["services"]["meilisearch"]["ports"])
        self.assertTrue(override["networks"]["private"]["internal"])
        self.assertIn("--data-checksums", override["services"]["juddges-postgres"]["environment"]["POSTGRES_INITDB_ARGS"])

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
