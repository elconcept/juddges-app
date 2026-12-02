#!/usr/bin/env python3
"""Capture a native snapshot from a frozen, disposable public loopback builder."""

import argparse
import json
import os
from pathlib import Path
import stat
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from seed import SeedError, SHA, checked_path, digest, file_hash, positive, regular_open, require, tree, write_json


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, *args, **kwargs):
        fp.close()
        raise SeedError("Meili redirects are forbidden")


def read_key(path):
    with regular_open(path) as source:
        require(os.fstat(source.fileno()).st_mode & 0o077 == 0, "master-key file must be private (0600)")
        value = source.read(4097).decode("ascii").strip()
    require(16 <= len(value) <= 4096 and all(33 <= ord(c) <= 126 for c in value), "invalid disposable master key")
    return value


class Client:
    def __init__(self, base_url, key):
        url = urllib.parse.urlsplit(base_url)
        require(url.scheme == "http" and url.hostname in ("127.0.0.1", "::1")
                and not url.username and not url.password and url.path in ("", "/")
                and not url.query and not url.fragment, "literal loopback HTTP Meili URL required")
        self.base, self.key = base_url.rstrip("/"), key
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def request(self, method, path):
        request = urllib.request.Request(self.base + path, method=method,
                                         data=b"" if method == "POST" else None,
                                         headers={"Authorization": "Bearer " + self.key})
        try:
            with self.opener.open(request, timeout=30) as response:
                require(response.status == (202 if method == "POST" else 200), "unexpected Meili response status")
                raw = response.read(4 * 1024 * 1024 + 1)
                require(len(raw) <= 4 * 1024 * 1024, "Meili response is too large")
                value = json.loads(raw)
                require(isinstance(value, dict), "malformed Meili response")
                return value
        except (urllib.error.URLError, OSError, ValueError) as exc:
            # Do not echo upstream bodies, request headers or opaque key values.
            raise SeedError("Meili request failed or returned invalid metadata") from exc

    def preflight(self, config_hash, documents, settings_sha256):
        require(self.request("GET", "/version").get("pkgVersion") == "1.49.0", "Meili version mismatch")
        indexes = self.request("GET", "/indexes?limit=2")
        require(indexes.get("total") == 1 and [item.get("uid") for item in indexes.get("results", [])] == ["judgments"], "public seed must contain only the judgments index")
        settings = self.request("GET", "/indexes/judgments/settings")
        require(digest(settings) == settings_sha256 and not settings.get("embedders")
                and "corpus_config_hash" in settings.get("filterableAttributes", []), "frozen lexical Meili settings mismatch")
        stats = self.request("GET", "/indexes/judgments/stats")
        require(stats.get("numberOfDocuments") == documents and stats.get("isIndexing") is False, "Meili is not idle or corpus count differs")
        query = urllib.parse.urlencode({"filter": 'corpus_config_hash = "' + config_hash + '"', "limit": 0})
        require(self.request("GET", "/indexes/judgments/documents?" + query).get("total") == documents, "Meili corpus marker count mismatch")
        tasks = self.request("GET", "/tasks?statuses=enqueued,processing,failed,canceled&limit=1")
        require(tasks.get("total") == 0 and tasks.get("results") == [], "pending or unsuccessful Meili tasks block sealing")
        return settings


def capture(base_url, key_file, data_dir, snapshot_path, receipt_path, config_hash,
            documents, settings_sha256, timeout=3600):
    require(SHA.fullmatch(config_hash) and SHA.fullmatch(settings_sha256), "exact config/settings hashes required")
    positive(documents, "document count")
    require(type(timeout) in (int, float) and timeout > 0, "positive snapshot deadline required")
    client = Client(base_url, read_key(key_file))
    data_dir = checked_path(data_dir)
    snapshot_path = checked_path(snapshot_path, must_exist=False)
    receipt_path = checked_path(receipt_path, must_exist=False)
    require(data_dir.is_dir() and snapshot_path.name == "data.ms.snapshot", "expected native data.ms snapshot path")
    require(not snapshot_path.exists() and not receipt_path.exists(), "snapshot/receipt must be new paths")
    require(data_dir not in snapshot_path.parents, "snapshot must be outside the live database directory")
    settings = client.preflight(config_hash, documents, settings_sha256)
    task = client.request("POST", "/snapshots")
    uid = task.get("taskUid")
    positive(uid, "snapshot task identifier", zero=True)
    require(task.get("type") == "snapshotCreation" and task.get("status") == "enqueued", "invalid snapshot task receipt")
    deadline = time.monotonic() + timeout
    while True:
        task = client.request("GET", "/tasks/%d" % uid)
        require(task.get("uid") == uid and task.get("type") == "snapshotCreation", "snapshot task identity mismatch")
        status = task.get("status")
        require(status in ("enqueued", "processing", "succeeded"), "native snapshot task did not succeed")
        if status == "succeeded":
            break
        require(time.monotonic() < deadline, "native snapshot deadline exceeded")
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    client.preflight(config_hash, documents, settings_sha256)
    try:
        snapshot_hash = file_hash(snapshot_path)
        snapshot_bytes = snapshot_path.stat().st_size
        data_bytes = sum(info.st_size for _, info in tree(data_dir) if stat.S_ISREG(info.st_mode))
        positive(snapshot_bytes, "native snapshot bytes")
        positive(data_bytes, "Meili data bytes")
    except OSError as exc:
        raise SeedError("completed native snapshot is missing or unreadable") from exc
    receipt = {"format": "juddges-meili-snapshot-v1", "version": "1.49.0", "index": "judgments",
               "config_hash": config_hash, "documents": documents,
               "settings": settings, "settings_sha256": settings_sha256, "task_uid": uid,
               "snapshot_sha256": snapshot_hash, "snapshot_bytes": snapshot_bytes, "data_bytes": data_bytes}
    write_json(receipt_path, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base-url", "key-file", "data-dir", "snapshot-path", "receipt-path", "config-hash", "settings-sha256"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--documents", required=True, type=int)
    parser.add_argument("--timeout", type=int, default=3600)
    try:
        capture(**vars(parser.parse_args(argv)))
        print("Native snapshot and public receipt created")
        return 0
    except (SeedError, OSError, UnicodeError) as exc:
        print("Snapshot failed: " + (str(exc) if isinstance(exc, SeedError) else type(exc).__name__), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
