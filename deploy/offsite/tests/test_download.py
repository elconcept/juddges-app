import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import seed
import test_seed


class DownloadTests(unittest.TestCase):
    pack = test_seed.SeedTests.pack

    def setUp(self):
        test_seed.SeedTests.setUp(self)
        self.pack()
        self.downloads = self.root / "downloads"
        self.calls = []
        self.bad = None
        fixture = self

        class Opener:
            def open(self, url, timeout):
                name = url.rsplit("/", 1)[-1]
                fixture.calls.append(name)
                data = (fixture.bundle / name).read_bytes()
                response = io.BytesIO(b"corrupt" if name == fixture.bad else data)
                response.url, response.status = url, 200
                return response

        self.opener = Opener()

    def download(self, **changes):
        args = dict(manifest_path=self.manifest, manifest_sha256=self.manifest_sha,
                    base_url="https://example.invalid/public-release", directory=self.downloads, reserve_bytes=0)
        args.update(changes)
        with patch.object(seed.urllib.request, "build_opener", return_value=self.opener):
            seed.download(**args)

    def test_verified_parts_are_written_sequentially_and_reused_on_next_call(self):
        self.download()
        expected = [part["name"] for name in ("postgres", "meili")
                    for part in seed.read_json(self.manifest)[name]["stream"]["parts"]]
        self.assertEqual(expected, self.calls)
        self.calls.clear()
        self.download()
        self.assertEqual([], self.calls)
        seed.verify_bundle(seed.read_json(self.manifest), self.downloads)

    def test_corrupt_response_is_not_promoted_and_existing_parts_are_not_overwritten(self):
        self.bad = "meili.part-00000"
        with self.assertRaises(seed.SeedError):
            self.download()
        self.assertFalse((self.downloads / self.bad).exists())
        self.assertTrue((self.downloads / (self.bad + ".partial")).exists())
        pg = self.downloads / "postgres.part-00000"
        self.assertEqual((self.bundle / pg.name).read_bytes(), pg.read_bytes())
        pg.write_bytes(b"operator changed this")
        with self.assertRaises(seed.SeedError):
            self.download()
        self.assertEqual(b"operator changed this", pg.read_bytes())

    def test_nonpublic_url_shape_rejected_without_opening_a_connection(self):
        for url in ("http://example.invalid/release", "https://secret@example.invalid/release",
                    "https://example.invalid/release?token=opaque"):
            with self.subTest(url=url), self.assertRaises(seed.SeedError):
                self.download(base_url=url)
        self.assertEqual([], self.calls)


if __name__ == "__main__":
    unittest.main()
