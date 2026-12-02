"""Exercise real archive bytes and destinations; Docker is the sole pack boundary."""

import copy
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import seed

PG_IMAGE = "ghcr.io/example/postgres@sha256:" + "a" * 64
MEILI_IMAGE = "ghcr.io/example/meili@sha256:" + "b" * 64
BUILDER = "e7010d81-c633-4117-b18e-d4af8d33c717"
CONTROL = {"state": "shut down", "system_identifier": "1234567890123456789",
           "data_checksum_version": "1", "catalog_version_number": "202307071"}


class SeedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pg = self.root / "source"
        for directory in ("global", "base/1", "pg_wal/archive_status", "pg_xact", "pg_tblspc"):
            (self.pg / directory).mkdir(parents=True, exist_ok=True)
        self.files = {"PG_VERSION": b"16\n", "global/pg_control": b"control bytes",
                      "base/1/123": b"physical HNSW and table bytes" * 200,
                      "pg_wal/000000010000000000000001": bytes(range(256)) * 20,
                      "pg_xact/0000": b"transaction status", "postgresql.conf": b"# configuration\n"}
        for name, value in self.files.items():
            (self.pg / name).write_bytes(value)
        self.snapshot = self.root / "native.snapshot"
        self.snapshot.write_bytes(b"opaque native Meili snapshot" * 100)
        cfg = {"model": "intfloat/multilingual-e5-base", "dimensions": 768}
        catalog = {"documents": 3, "chunks": 10, "config": cfg, "config_hash": seed.digest(cfg)}
        self.audit = {"format": "juddges-public-seed-audit-v1", "fresh_builder_id": BUILDER,
                      "system_identifier": CONTROL["system_identifier"], "postgres_major": 16,
                      "pgvector_version": "0.8.2", "sealed": True,
                      "private_relations_empty": True, "current_run_id": "test-run",
                      "config": cfg, "config_hash": seed.digest(cfg),
                      "catalog": catalog, "catalog_sha256": seed.catalog_asset_sha256(catalog),
                      "documents": 3, "chunks": 10,
                      "migrations": [{"name": "20261130000001_synology_halfvec768.sql", "sha": "c" * 64}]}
        settings = {"embedders": {}, "filterableAttributes": ["corpus_config_hash"]}
        self.meili = {"format": "juddges-meili-snapshot-v1", "version": "1.49.0",
                      "index": "judgments", "config_hash": seed.digest(cfg), "documents": 3,
                      "settings": settings, "settings_sha256": seed.digest(settings),
                      "task_uid": 17, "snapshot_sha256": seed.file_hash(self.snapshot),
                      "snapshot_bytes": self.snapshot.stat().st_size, "data_bytes": 20000}
        self.bundle = self.root / "bundle"
        self.dest = self.root / "new-install"

    def pack(self, **changes):
        args = dict(pgdata=self.pg, snapshot=self.snapshot, audit=self.audit,
                    meili_receipt=self.meili, output=self.bundle, pg_image=PG_IMAGE,
                    meili_image=MEILI_IMAGE, source_revision="d" * 40,
                    fresh_builder_id=BUILDER, part_bytes=600)
        args.update(changes)
        with patch.object(seed, "read_control", return_value=CONTROL):
            result = seed.pack(**args)
        self.manifest = self.bundle / "manifest.json"
        self.manifest_sha = seed.file_hash(self.manifest)
        return result

    def restore(self, **changes):
        args = dict(manifest_path=self.manifest, manifest_sha256=self.manifest_sha,
                    bundle=self.bundle, destination=self.dest, pg_image=PG_IMAGE,
                    meili_image=MEILI_IMAGE, reserve_bytes=0)
        args.update(changes)
        return seed.restore(**args)

    def rewrite(self, manifest):
        self.manifest.write_text(seed.canonical(manifest) + "\n")
        self.manifest_sha = seed.file_hash(self.manifest)

    def replace_pg_archive(self, entries, logical_bytes=None):
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w:gz") as archive:
            for name, kind, value in entries:
                info = tarfile.TarInfo(name)
                info.type = kind
                if kind == tarfile.REGTYPE:
                    info.size = len(value)
                    archive.addfile(info, io.BytesIO(value))
                else:
                    info.linkname = value
                    archive.addfile(info)
        data = out.getvalue()
        path = self.bundle / "postgres.part-00000"
        path.write_bytes(data)
        manifest = json.loads(self.manifest.read_text())
        manifest["postgres"]["stream"] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "parts": [{"name": path.name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}]}
        if logical_bytes is not None:
            manifest["postgres"]["logical_bytes"] = logical_bytes
        self.rewrite(manifest)

    def test_round_trip_preserves_full_cluster_and_native_snapshot(self):
        manifest = self.pack()
        self.assertGreater(len(manifest["meili"]["stream"]["parts"]), 1)
        result = self.restore()
        self.assertEqual("restored", result["phase"])
        for name, value in self.files.items():
            self.assertEqual(value, (self.dest / "postgres" / name).read_bytes())
        self.assertTrue((self.dest / "postgres/pg_tblspc").is_dir())
        self.assertEqual(self.snapshot.read_bytes(), (self.dest / "staging/data.ms.snapshot").read_bytes())
        self.assertEqual(manifest, json.loads((self.dest / "manifest.json").read_text()))
        self.assertEqual(self.manifest_sha, result["manifest_sha256"])
        self.assertEqual(0o600, (self.dest / "postgres/PG_VERSION").stat().st_mode & 0o777)
        self.assertEqual([], list((self.dest / "meili").iterdir()))

    def test_reading_source_may_update_atime_without_invalidating_frozen_data(self):
        for name in self.files:
            path = self.pg / name
            os.utime(path, ns=(0, path.stat().st_mtime_ns))
        self.pack()
        self.restore()

    def test_profile_must_be_the_one_in_the_catalog(self):
        audit = copy.deepcopy(self.audit)
        audit["catalog"]["config_hash"] = "0" * 64
        audit["catalog_sha256"] = seed.catalog_asset_sha256(audit["catalog"])
        with self.assertRaises(seed.SeedError):
            self.pack(audit=audit)

    def test_real_catalog_asset_hash_includes_its_terminal_newline(self):
        from scripts.corpus.release import json_file
        path = json_file(self.root / "real-release", "catalog.json", self.audit["catalog"])
        self.assertTrue(path.read_bytes().endswith(b"\n"))
        audit = dict(self.audit, catalog_sha256=seed.file_hash(path))
        self.assertNotEqual(seed.digest(audit["catalog"]), audit["catalog_sha256"])
        self.pack(audit=audit)
        self.restore()

    def test_manifest_bytes_are_preserved_for_later_independent_hash_verification(self):
        manifest = self.pack()
        self.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
        self.manifest_sha = seed.file_hash(self.manifest)
        self.restore()
        self.assertEqual(self.manifest_sha, seed.file_hash(self.dest / "manifest.json"))

    def test_pack_output_cannot_be_created_inside_pgdata(self):
        output = self.pg / "bundle"
        with self.assertRaises(seed.SeedError):
            self.pack(output=output)
        self.assertFalse(output.exists())

    def test_running_or_recovery_cluster_is_not_packable(self):
        for name in ("postmaster.pid", "standby.signal", "recovery.signal", "backup_label"):
            with self.subTest(name=name):
                path = self.pg / name
                path.write_text("present")
                with self.assertRaises(seed.SeedError):
                    self.pack()
                self.assertFalse(self.bundle.exists())
                path.unlink()
        with patch.object(seed, "read_control", return_value=dict(CONTROL, state="in production")):
            with self.assertRaises(seed.SeedError):
                seed.pack(self.pg, self.snapshot, self.audit, self.meili, self.bundle,
                          PG_IMAGE, MEILI_IMAGE, "d" * 40, BUILDER)
        self.assertFalse(self.bundle.exists())

    def test_pack_rejects_source_links_and_external_tablespaces(self):
        (self.pg / "pg_tblspc/16384").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(seed.SeedError):
            self.pack()
        self.assertFalse(self.bundle.exists())

    def test_pack_binds_audit_and_receipt_to_physical_cluster(self):
        for field, value in (("system_identifier", "999"), ("sealed", False),
                             ("private_relations_empty", False), ("fresh_builder_id", "wrong"),
                             ("config_hash", "e" * 64), ("catalog_sha256", "e" * 64)):
            with self.subTest(field=field):
                audit = dict(self.audit, **{field: value})
                with self.assertRaises(seed.SeedError):
                    self.pack(audit=audit)
                self.assertFalse(self.bundle.exists())
        with self.assertRaises(seed.SeedError):
            self.pack(meili_receipt=dict(self.meili, documents=4))

    def test_manifest_and_images_must_match_before_destination_creation(self):
        self.pack()
        for changes in ({"manifest_sha256": "0" * 64}, {"pg_image": PG_IMAGE.replace("a" * 64, "f" * 64)},
                        {"meili_image": "ghcr.io/example/meili:latest"}):
            with self.subTest(changes=changes), self.assertRaises(seed.SeedError):
                self.restore(**changes)
            self.assertFalse(self.dest.exists())

    def test_corrupt_missing_and_truncated_parts_fail_before_destination_creation(self):
        manifest = self.pack()
        first = self.bundle / manifest["postgres"]["stream"]["parts"][0]["name"]
        original = first.read_bytes()
        for bad in (b"wrong", original[:-1], None):
            if bad is None:
                first.unlink()
            else:
                first.write_bytes(bad)
            with self.assertRaises(seed.SeedError):
                self.restore()
            self.assertFalse(self.dest.exists())
            first.write_bytes(original)

    def test_duplicate_reordered_and_traversal_part_names_are_rejected(self):
        original = self.pack()
        for change in ("duplicate", "reorder", "traversal"):
            manifest = copy.deepcopy(original)
            parts = manifest["meili"]["stream"]["parts"]
            if change == "duplicate":
                parts.append(dict(parts[0]))
            elif change == "reorder":
                parts[0], parts[1] = parts[1], parts[0]
            else:
                parts[0]["name"] = "../native.snapshot"
            self.rewrite(manifest)
            with self.subTest(change=change), self.assertRaises(seed.SeedError):
                self.restore()
            self.assertFalse(self.dest.exists())

    def test_whole_stream_hash_is_checked_independently_of_part_hashes(self):
        manifest = self.pack()
        manifest["postgres"]["stream"]["sha256"] = "0" * 64
        self.rewrite(manifest)
        with self.assertRaises(seed.SeedError):
            self.restore()
        self.assertFalse(self.dest.exists())

    def test_existing_empty_and_nonempty_destinations_are_never_overwritten(self):
        self.pack()
        self.dest.mkdir()
        with self.assertRaises(seed.SeedError):
            self.restore()
        marker = self.dest / "production"
        marker.write_bytes(b"must survive")
        with self.assertRaises(seed.SeedError):
            self.restore()
        self.assertEqual(b"must survive", marker.read_bytes())
        self.assertEqual([marker], list(self.dest.iterdir()))

    def test_symlink_destination_ancestor_or_part_is_refused(self):
        manifest = self.pack()
        link = self.root / "link"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(seed.SeedError):
            self.restore(destination=link / "new-install")
        self.dest.symlink_to(self.root / "missing")
        with self.assertRaises(seed.SeedError):
            self.restore()
        self.dest.unlink()
        part = self.bundle / manifest["postgres"]["stream"]["parts"][0]["name"]
        other = self.root / "other"
        part.rename(other)
        part.symlink_to(other)
        with self.assertRaises(seed.SeedError):
            self.restore()
        self.assertFalse(self.dest.exists())

    def test_archive_paths_links_specials_and_duplicate_members_fail_closed(self):
        self.pack()
        cases = [[("../../escaped", tarfile.REGTYPE, b"bad")],
                 [("/absolute", tarfile.REGTYPE, b"bad")],
                 [("pg_wal/link", tarfile.SYMTYPE, "../../escaped")],
                 [("file", tarfile.LNKTYPE, "PG_VERSION")],
                 [("fifo", tarfile.FIFOTYPE, "")],
                 [("same", tarfile.REGTYPE, b"a"), ("same", tarfile.REGTYPE, b"b")]]
        for i, entries in enumerate(cases):
            with self.subTest(entries=entries):
                self.replace_pg_archive(entries)
                dest = self.root / ("bad-" + str(i))
                with self.assertRaises(seed.SeedError):
                    self.restore(destination=dest)
                self.assertEqual("failed", json.loads((dest / "restore-state.json").read_text())["phase"])
        self.assertFalse((self.root / "escaped").exists())

    def test_unpacked_size_limit_stops_archive_before_oversized_file(self):
        self.pack()
        self.replace_pg_archive([("big", tarfile.REGTYPE, b"x" * 50)], logical_bytes=5)
        with self.assertRaises(seed.SeedError):
            self.restore()
        self.assertFalse((self.dest / "postgres/big").exists())
        self.assertEqual("failed", json.loads((self.dest / "restore-state.json").read_text())["phase"])

    def test_free_space_checked_before_extraction(self):
        self.pack()
        usage = type("Usage", (), {"free": 1})()
        with patch.object(seed.shutil, "disk_usage", return_value=usage), self.assertRaises(seed.SeedError):
            self.restore()
        self.assertFalse(self.dest.exists())

    def test_partial_extraction_is_never_marked_ready_or_reused(self):
        self.pack()
        with patch.object(seed, "extract_pg", side_effect=OSError("disk full")):
            with self.assertRaises(seed.SeedError):
                self.restore()
        self.assertEqual("failed", json.loads((self.dest / "restore-state.json").read_text())["phase"])
        with self.assertRaises(seed.SeedError):
            self.restore()

    def test_missing_pg_control_or_wrong_major_fails(self):
        (self.pg / "PG_VERSION").write_text("17\n")
        with self.assertRaises(seed.SeedError):
            self.pack()
        (self.pg / "PG_VERSION").write_text("16\n")
        (self.pg / "global/pg_control").unlink()
        with self.assertRaises(seed.SeedError):
            self.pack()


if __name__ == "__main__":
    unittest.main()
