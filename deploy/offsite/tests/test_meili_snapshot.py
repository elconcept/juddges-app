import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import seed
import meili_snapshot


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.key = self.root / "disposable-key"
        self.key.write_text("disposable-test-key-never-a-production-credential")
        self.key.chmod(0o600)
        self.data = self.root / "data.ms"
        self.data.mkdir()
        (self.data / "data.mdb").write_bytes(b"indexed state")
        self.snapshot = self.root / "data.ms.snapshot"
        self.receipt = self.root / "receipt.json"
        self.settings = {"embedders": {}, "filterableAttributes": ["corpus_config_hash"]}
        self.requests = []
        self.version, self.documents, self.total, self.task_status = "1.49.0", 3, 0, "succeeded"
        self.make_file, self.task_uid, self.redirect = True, 17, False
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.respond()

            def do_POST(self):
                self.respond()

            def respond(self):
                fixture.requests.append((self.command, self.path))
                if fixture.redirect:
                    self.send_response(302)
                    self.send_header("Location", "https://example.invalid/never-send-key")
                    self.end_headers()
                    return
                if self.path == "/version":
                    value = {"pkgVersion": fixture.version}
                elif self.path.startswith("/indexes? limit"):
                    value = {}
                elif self.path.startswith("/indexes?"):
                    value = {"total": 1, "results": [{"uid": "judgments"}]}
                elif self.path == "/indexes/judgments/settings":
                    value = fixture.settings
                elif self.path == "/indexes/judgments/stats":
                    value = {"numberOfDocuments": fixture.documents, "isIndexing": False}
                elif self.path.startswith("/indexes/judgments/documents?"):
                    value = {"total": fixture.documents, "results": []}
                elif self.path.startswith("/tasks?"):
                    value = {"total": fixture.total, "results": []}
                elif self.path == "/snapshots":
                    value = {"taskUid": fixture.task_uid, "status": "enqueued", "type": "snapshotCreation"}
                elif self.path == "/tasks/17":
                    if fixture.make_file:
                        fixture.snapshot.write_bytes(b"native snapshot from server")
                    value = {"uid": 17, "status": fixture.task_status, "type": "snapshotCreation"}
                else:
                    self.send_error(404)
                    return
                body = json.dumps(value).encode()
                self.send_response(202 if self.command == "POST" else 200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = "http://127.0.0.1:%d" % self.server.server_port

    def capture(self, **changes):
        args = dict(base_url=self.url, key_file=self.key, data_dir=self.data,
                    snapshot_path=self.snapshot, receipt_path=self.receipt,
                    config_hash="a" * 64, documents=3,
                    settings_sha256=seed.digest(self.settings), timeout=1)
        args.update(changes)
        return meili_snapshot.capture(**args)

    def test_native_snapshot_task_is_awaited_and_receipt_contains_only_public_metadata(self):
        receipt = self.capture()
        self.assertEqual("juddges-meili-snapshot-v1", receipt["format"])
        self.assertEqual(hashlib.sha256(self.snapshot.read_bytes()).hexdigest(), receipt["snapshot_sha256"])
        self.assertEqual(len(b"indexed state"), receipt["data_bytes"])
        self.assertEqual([("POST", "/snapshots")], [row for row in self.requests if row[0] == "POST"])
        self.assertIn(("GET", "/tasks/17"), self.requests)
        self.assertNotIn(self.key.read_text(), self.receipt.read_text())
        self.assertEqual(receipt, seed.read_json(self.receipt))

    def test_remote_or_credentialed_urls_fail_before_request(self):
        for url in ("http://example.org", "https://127.0.0.1", "http://localhost", "http://key@127.0.0.1", self.url + "/ingest/meili/"):
            with self.subTest(url=url), self.assertRaises(seed.SeedError):
                self.capture(base_url=url)
        self.assertEqual([], self.requests)

    def test_mismatched_version_count_or_settings_fails_before_snapshot(self):
        for field, value in (("version", "1.50.0"), ("documents", 4), ("total", 1)):
            with self.subTest(field=field):
                old = getattr(self, field)
                setattr(self, field, value)
                with self.assertRaises(seed.SeedError):
                    self.capture()
                setattr(self, field, old)
        with self.assertRaises(seed.SeedError):
            self.capture(settings_sha256="0" * 64)
        self.assertFalse(any(method == "POST" for method, _ in self.requests))
        self.assertFalse(self.receipt.exists())

    def test_failed_or_unknown_task_never_yields_receipt(self):
        for status in ("failed", "canceled", "unknown"):
            self.task_status = status
            with self.subTest(status=status), self.assertRaises(seed.SeedError):
                self.capture()
            self.snapshot.unlink(missing_ok=True)
        self.assertFalse(self.receipt.exists())

    def test_missing_native_file_and_malformed_task_identifier_are_rejected(self):
        self.make_file = False
        with self.assertRaises(seed.SeedError):
            self.capture()
        self.task_uid = True
        with self.assertRaises(seed.SeedError):
            self.capture()
        self.assertFalse(self.receipt.exists())

    def test_preexisting_snapshot_or_world_readable_key_is_rejected(self):
        self.snapshot.write_bytes(b"existing")
        with self.assertRaises(seed.SeedError):
            self.capture()
        self.snapshot.unlink()
        self.key.chmod(0o644)
        with self.assertRaises(seed.SeedError):
            self.capture()
        self.assertEqual([], self.requests)

    def test_no_redirect_can_forward_master_key(self):
        self.redirect = True
        with self.assertRaises(seed.SeedError) as caught:
            self.capture()
        self.assertNotIn(self.key.read_text(), str(caught.exception))
        self.assertEqual([("GET", "/version")], self.requests)


if __name__ == "__main__":
    unittest.main()
