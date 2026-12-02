#!/usr/bin/env python3
"""Transport a fresh public whole-cluster seed; never replace an existing database.

No database indexes are built here. Runtime activation is a separate, isolated
step in runtime.py. Python 3.8+ standard library only.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tarfile
import urllib.parse
import urllib.request
import uuid

FORMAT = "juddges-offsite-seed-v1"
CHUNK = 1024 * 1024
PART_BYTES = 1_400_000_000
MAX_PART = 1_500_000_000
RESERVE = 10 * 1024**3
SHA = re.compile(r"[0-9a-f]{64}\Z")
IMAGE = re.compile(r"[a-z0-9][a-z0-9./:_-]*@sha256:[0-9a-f]{64}\Z")
FORBIDDEN_PG = ("postmaster.pid", "standby.signal", "recovery.signal", "backup_label", "tablespace_map")


class SeedError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise SeedError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def catalog_asset_sha256(value):
    # scripts/corpus/release.json_file writes canonical JSON followed by LF.
    # runs.catalog_sha256 is that file's SHA, unlike the structural config hash.
    return hashlib.sha256((canonical(value) + "\n").encode("utf-8")).hexdigest()


def checked_path(value, must_exist=True):
    """Reject links in every existing component; never resolve through one."""
    path = Path(value)
    require(".." not in path.parts, "parent traversal is not allowed")
    path = Path(os.path.abspath(str(path)))
    require(not any(ord(c) < 32 or c in "\\," for c in str(path)), "unsafe local path")
    current = Path(path.anchor)
    for i, part in enumerate(path.parts[1:]):
        current /= part
        try:
            mode = current.lstat().st_mode
        except FileNotFoundError:
            require(not must_exist and current == path, "path parent does not exist")
            return path
        require(not stat.S_ISLNK(mode), "filesystem links are not allowed")
        if i < len(path.parts) - 2:
            require(stat.S_ISDIR(mode), "path ancestor is not a directory")
    return path


def new_directory(value):
    path = checked_path(value, must_exist=False)
    require(not path.exists(), "destination already exists; choose a new path")
    path.mkdir(mode=0o700)
    sync_directory(path.parent)
    return path


def sync_directory(path):
    fd = os.open(str(path), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def regular_open(value):
    path = checked_path(value)
    fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise SeedError("expected a regular file without hard links")
    return os.fdopen(fd, "rb")


def file_hash(path):
    h = hashlib.sha256()
    with regular_open(path) as source:
        for data in iter(lambda: source.read(CHUNK), b""):
            h.update(data)
    return h.hexdigest()


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    with regular_open(path) as source:
        data = source.read(32 * 1024 * 1024 + 1)
    require(len(data) <= 32 * 1024 * 1024, "JSON metadata is too large")
    try:
        return json.loads(data, object_pairs_hook=pairs, parse_constant=lambda _: require(False, "nonfinite JSON value"))
    except (ValueError, UnicodeError) as exc:
        raise SeedError("invalid JSON metadata") from exc


def write_json(path, value, replace=False):
    path = checked_path(path, must_exist=False)
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    fd = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as target:
        target.write((canonical(value) + "\n").encode("utf-8"))
        target.flush()
        os.fsync(target.fileno())
    if replace:
        os.replace(str(temporary), str(path))
    else:
        # Hard-link publication is exclusive; immediately drop the temporary name.
        os.link(str(temporary), str(path))
        temporary.unlink()
    sync_directory(path.parent)


def positive(value, label, zero=False):
    require(type(value) is int and value >= (0 if zero else 1), "invalid " + label)
    return value


def image_ref(value):
    require(isinstance(value, str) and IMAGE.fullmatch(value), "an exact image digest is required")
    return value


def tree(root):
    root = checked_path(root)
    require(root.is_dir(), "data path is not a directory")
    result = []
    def failed_walk(error):
        raise SeedError("cannot enumerate the complete data tree") from error
    for parent, directories, files in os.walk(str(root), followlinks=False, onerror=failed_walk):
        for name in sorted(directories + files):
            path = Path(parent) / name
            info = path.lstat()
            require(stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode), "data tree contains a link or special file")
            require(not stat.S_ISREG(info.st_mode) or info.st_nlink == 1, "data tree contains a hard link")
            result.append((path.relative_to(root).as_posix(), info))
    return sorted(result, key=lambda item: item[0])


def check_pg(root):
    entries = tree(root)
    require(not any((root / name).exists() for name in FORBIDDEN_PG), "running, recovery or backup PostgreSQL state")
    require((root / "PG_VERSION").is_file() and (root / "PG_VERSION").read_text().strip() == "16", "PostgreSQL 16 is required")
    require((root / "global/pg_control").is_file(), "missing PostgreSQL control file")
    for name in ("base", "global", "pg_wal", "pg_xact", "pg_tblspc"):
        require((root / name).is_dir(), "incomplete whole PostgreSQL cluster")
    require(not any((root / "pg_tblspc").iterdir()), "external tablespaces are unsupported")
    return entries


def stable_inventory(entries):
    # Reading a frozen file can update atime; it must not alter content or ownership.
    return [(name, info.st_ino, info.st_mode, info.st_uid, info.st_gid,
             info.st_size, info.st_mtime_ns, info.st_ctime_ns) for name, info in entries]


def read_control(root, image):
    from runtime import read_control as probe
    return probe(root, image)


def audit_identity(audit, receipt, builder_id):
    try:
        require(str(uuid.UUID(builder_id)) == builder_id == audit["fresh_builder_id"], "fresh builder identity mismatch")
        require(audit["format"] == "juddges-public-seed-audit-v1" and audit["sealed"] is True
                and audit["private_relations_empty"] is True, "a sealed public builder audit is required")
        require(audit["postgres_major"] == 16 and audit["pgvector_version"] == "0.8.2", "PostgreSQL/pgvector audit mismatch")
        require(str(audit["system_identifier"]).isdigit(), "invalid cluster identity")
        require(audit["config_hash"] == digest(audit["config"]), "configuration checksum mismatch")
        require(audit["catalog_sha256"] == catalog_asset_sha256(audit["catalog"]), "catalog checksum mismatch")
        require(audit["catalog"]["config_hash"] == audit["config_hash"]
                and audit["catalog"]["config"] == audit["config"], "catalog/profile mismatch")
        require(audit["config"]["dimensions"] == 768 and isinstance(audit["current_run_id"], str)
                and bool(audit["current_run_id"]), "invalid corpus profile/run")
        for key in ("documents", "chunks"):
            positive(audit[key], key, zero=key == "chunks")
            require(audit[key] == audit["catalog"][key], "catalog count mismatch")
        ledger = audit["migrations"]
        require(isinstance(ledger, list) and bool(ledger), "migration ledger is required")
        names = set()
        for row in ledger:
            require(re.fullmatch(r"[0-9]{14}_[a-zA-Z0-9_-]+\.sql", row["name"])
                    and SHA.fullmatch(row["sha"]) and row["name"] not in names, "invalid migration ledger")
            names.add(row["name"])
        require(receipt["format"] == "juddges-meili-snapshot-v1" and receipt["version"] == "1.49.0"
                and receipt["index"] == "judgments", "native Meili snapshot receipt mismatch")
        require(receipt["config_hash"] == audit["config_hash"] and receipt["documents"] == audit["documents"], "PostgreSQL/Meili corpus mismatch")
        require(receipt["settings_sha256"] == digest(receipt["settings"])
                and not receipt["settings"].get("embedders"), "Meili must use frozen lexical settings")
        positive(receipt["snapshot_bytes"], "snapshot bytes")
        positive(receipt["data_bytes"], "Meili data bytes")
        positive(receipt["task_uid"], "snapshot task", zero=True)
        require(SHA.fullmatch(receipt["snapshot_sha256"]), "invalid native snapshot checksum")
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, SeedError):
            raise
        raise SeedError("malformed public seed audit or Meili receipt") from exc


class PartWriter:
    def __init__(self, directory, prefix, limit):
        self.directory, self.prefix, self.limit = directory, prefix, limit
        self.target = None
        self.parts, self.total, self.whole = [], 0, hashlib.sha256()

    def write(self, data):
        size = len(data)
        while data:
            if self.target is None:
                name = "%s.part-%05d" % (self.prefix, len(self.parts))
                self.target = open(self.directory / name, "xb")
                os.chmod(self.directory / name, 0o600)
                self.part = {"name": name, "bytes": 0}
                self.hash = hashlib.sha256()
            piece = data[:self.limit - self.part["bytes"]]
            self.target.write(piece)
            self.hash.update(piece)
            self.whole.update(piece)
            self.part["bytes"] += len(piece)
            self.total += len(piece)
            data = data[len(piece):]
            if self.part["bytes"] == self.limit:
                self.close_part()
        return size

    def close_part(self):
        if self.target is not None:
            self.target.flush()
            os.fsync(self.target.fileno())
            self.target.close()
            self.target = None
            self.part["sha256"] = self.hash.hexdigest()
            self.parts.append(self.part)

    def flush(self):
        if self.target:
            self.target.flush()

    def finish(self):
        self.close_part()
        return {"bytes": self.total, "sha256": self.whole.hexdigest(), "parts": self.parts}


def pack(pgdata, snapshot, audit, meili_receipt, output, pg_image, meili_image,
         source_revision, fresh_builder_id, part_bytes=PART_BYTES):
    pgdata, snapshot = checked_path(pgdata), checked_path(snapshot)
    output = checked_path(output, must_exist=False)
    require(pgdata not in output.parents and pgdata not in snapshot.parents,
            "bundle output and Meili snapshot must be outside PGDATA")
    image_ref(pg_image)
    image_ref(meili_image)
    require(re.fullmatch(r"[0-9a-f]{40}", source_revision), "exact source commit required")
    require(type(part_bytes) is int and 0 < part_bytes < MAX_PART, "invalid part size")
    entries = check_pg(pgdata)
    owner = pgdata.stat()
    require(all((info.st_uid, info.st_gid) == (owner.st_uid, owner.st_gid) for _, info in entries), "mixed PostgreSQL ownership is unsupported")
    audit_identity(audit, meili_receipt, fresh_builder_id)
    control = read_control(pgdata, pg_image)
    require(control["state"] == "shut down" and control["system_identifier"] == audit["system_identifier"], "audit/control state mismatch")
    control_sha = file_hash(pgdata / "global/pg_control")
    require(snapshot.stat().st_size == meili_receipt["snapshot_bytes"]
            and file_hash(snapshot) == meili_receipt["snapshot_sha256"], "native snapshot differs from receipt")
    output = new_directory(output)
    writer = PartWriter(output, "postgres", part_bytes)
    try:
        with gzip.GzipFile(fileobj=writer, mode="wb", compresslevel=1, mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w|", format=tarfile.PAX_FORMAT) as archive:
                for name, info in entries:
                    path = pgdata / name
                    member = archive.gettarinfo(str(path), arcname=name)
                    member.uname = member.gname = ""
                    member.mode = 0o700 if member.isdir() else 0o600
                    if member.isfile():
                        with regular_open(path) as source:
                            before = os.fstat(source.fileno())
                            require((before.st_size, before.st_mtime_ns) == (info.st_size, info.st_mtime_ns), "PostgreSQL source changed during pack")
                            archive.addfile(member, source)
                            after = os.fstat(source.fileno())
                            require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns), "PostgreSQL source changed during pack")
                    else:
                        require(member.isdir(), "PostgreSQL source changed during pack")
                        archive.addfile(member)
        pg_stream = writer.finish()
    finally:
        writer.close_part()
    writer = PartWriter(output, "meili", part_bytes)
    try:
        with regular_open(snapshot) as source:
            shutil.copyfileobj(source, writer, CHUNK)
        meili_stream = writer.finish()
    finally:
        writer.close_part()
    require(meili_stream["sha256"] == meili_receipt["snapshot_sha256"]
            and meili_stream["bytes"] == meili_receipt["snapshot_bytes"], "native snapshot changed during pack")
    require(stable_inventory(check_pg(pgdata)) == stable_inventory(entries) and read_control(pgdata, pg_image) == control
            and file_hash(pgdata / "global/pg_control") == control_sha, "PostgreSQL source changed during pack")
    manifest = {"format": FORMAT, "platform": "linux/amd64", "source_revision": source_revision,
                "fresh_builder_id": fresh_builder_id, "audit": audit,
                "postgres": {"image": pg_image, "major": 16, "uid": owner.st_uid, "gid": owner.st_gid,
                             "control": control, "control_sha256": control_sha,
                             "ledger_sha256": digest(audit["migrations"]),
                             "logical_bytes": sum(info.st_size for _, info in entries if stat.S_ISREG(info.st_mode)),
                             "file_count": sum(stat.S_ISREG(info.st_mode) for _, info in entries),
                             "entry_count": len(entries), "stream": pg_stream},
                "meili": {"image": meili_image, "uid": 1000, "gid": 1000,
                          "receipt": meili_receipt, "logical_bytes": meili_receipt["data_bytes"], "stream": meili_stream}}
    validate_manifest(manifest)
    write_json(output / "manifest.json", manifest)
    return manifest


def validate_manifest(manifest):
    try:
        require(manifest["format"] == FORMAT and manifest["platform"] == "linux/amd64", "unsupported seed format/platform")
        require(re.fullmatch(r"[0-9a-f]{40}", manifest["source_revision"]), "invalid source commit")
        audit_identity(manifest["audit"], manifest["meili"]["receipt"], manifest["fresh_builder_id"])
        pg = manifest["postgres"]
        require(pg["major"] == 16 and pg["control"]["state"] == "shut down"
                and pg["control"]["system_identifier"] == manifest["audit"]["system_identifier"], "invalid PostgreSQL control identity")
        require(SHA.fullmatch(pg["control_sha256"]) and pg["ledger_sha256"] == digest(manifest["audit"]["migrations"]), "invalid PostgreSQL control/ledger hash")
        positive(pg["file_count"], "file count")
        require(positive(pg["entry_count"], "entry count") >= pg["file_count"], "invalid entry count")
        require((manifest["meili"]["uid"], manifest["meili"]["gid"]) == (1000, 1000), "invalid Meili owner")
        for name in ("postgres", "meili"):
            item = manifest[name]
            image_ref(item["image"])
            positive(item["uid"], "UID", zero=True)
            positive(item["gid"], "GID", zero=True)
            positive(item["logical_bytes"], "unpacked bytes")
            stream = item["stream"]
            require(SHA.fullmatch(stream["sha256"]) and isinstance(stream["parts"], list)
                    and bool(stream["parts"]), "invalid stream metadata")
            total = 0
            for i, part in enumerate(stream["parts"]):
                require(part["name"] == "%s.part-%05d" % (name, i)
                        and SHA.fullmatch(part["sha256"]), "invalid or unordered part")
                total += positive(part["bytes"], "part bytes")
                require(part["bytes"] < MAX_PART, "part exceeds release asset limit")
            require(total == stream["bytes"], "stream size mismatch")
        receipt, stream = manifest["meili"]["receipt"], manifest["meili"]["stream"]
        require(receipt["snapshot_sha256"] == stream["sha256"] and receipt["snapshot_bytes"] == stream["bytes"]
                and receipt["data_bytes"] == manifest["meili"]["logical_bytes"], "native snapshot receipt mismatch")
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, SeedError):
            raise
        raise SeedError("malformed seed manifest") from exc
    return manifest


def load_manifest(path, expected_sha256):
    require(isinstance(expected_sha256, str) and SHA.fullmatch(expected_sha256)
            and file_hash(path) == expected_sha256, "manifest checksum mismatch")
    return validate_manifest(read_json(path))


class JoinedParts(io.RawIOBase):
    """Bounded concatenation, checking parts and the whole stream as consumed."""
    def __init__(self, directory, stream):
        self.directory, self.stream = checked_path(directory), stream
        self.index, self.source, self.count = 0, None, 0
        self.whole, self.done = hashlib.sha256(), False

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.done:
            return 0
        while True:
            if self.source is None:
                if self.index == len(self.stream["parts"]):
                    require(self.count == self.stream["bytes"] and self.whole.hexdigest() == self.stream["sha256"], "whole stream checksum mismatch")
                    self.done = True
                    return 0
                self.part = self.stream["parts"][self.index]
                self.source = regular_open(self.directory / self.part["name"])
                self.part_hash, self.part_count = hashlib.sha256(), 0
            data = self.source.read(len(buffer))
            if data:
                self.part_hash.update(data)
                self.whole.update(data)
                self.part_count += len(data)
                self.count += len(data)
                require(self.part_count <= self.part["bytes"], "oversized bundle part")
                buffer[:len(data)] = data
                return len(data)
            self.source.close()
            self.source = None
            require(self.part_count == self.part["bytes"] and self.part_hash.hexdigest() == self.part["sha256"], "bundle part checksum mismatch")
            self.index += 1

    def close(self):
        if self.source:
            self.source.close()
        super().close()


def verify_bundle(manifest, directory):
    try:
        for name in ("postgres", "meili"):
            with io.BufferedReader(JoinedParts(directory, manifest[name]["stream"])) as source:
                while source.read(CHUNK):
                    pass
    except OSError as exc:
        raise SeedError("missing or unreadable bundle part") from exc


def owner(path, uid, gid):
    if os.geteuid() == 0:
        os.chown(str(path), uid, gid, follow_symlinks=False)
    else:
        require((os.geteuid(), os.getegid()) == (uid, gid), "restore requires root or the exact data owner")


def extract_pg(source, destination, metadata):
    total, files, count, seen = 0, 0, 0, set()
    with gzip.GzipFile(fileobj=source, mode="rb") as zipped:
        with tarfile.open(fileobj=zipped, mode="r|") as archive:
            for member in archive:
                name = member.name.rstrip("/")
                parts = name.split("/")
                require(name and not name.startswith("/") and "\\" not in name
                        and not any(p in ("", ".", "..") for p in parts)
                        and not any(ord(c) < 32 for c in name), "unsafe archive member path")
                require(name not in seen and (member.isfile() or member.isdir())
                        and not member.issparse(), "archive links, specials or duplicates are unsupported")
                seen.add(name)
                count += 1
                require(count <= metadata["entry_count"], "too many archive entries")
                path = destination.joinpath(*parts)
                require(path.parent.is_dir(), "archive parent directory must precede its children")
                if member.isdir():
                    path.mkdir(mode=0o700)
                else:
                    require(member.size >= 0 and total + member.size <= metadata["logical_bytes"], "archive exceeds declared unpacked size")
                    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(fd, "wb") as target, archive.extractfile(member) as content:
                        shutil.copyfileobj(content, target, CHUNK)
                    require(path.stat().st_size == member.size, "truncated archive member")
                    total += member.size
                    files += 1
                owner(path, metadata["uid"], metadata["gid"])
                if member.isfile():
                    with regular_open(path) as persisted:
                        os.fsync(persisted.fileno())
        # Consume gzip footer and any buffered transport bytes, including CRC checks.
        require(not zipped.read(CHUNK), "unexpected trailing archive payload")
    while source.read(CHUNK):
        pass
    require(total == metadata["logical_bytes"] and files == metadata["file_count"]
            and count == metadata["entry_count"], "incomplete archive inventory")
    check_pg(destination)
    require(file_hash(destination / "global/pg_control") == metadata["control_sha256"], "restored control file mismatch")
    for name, info in reversed(tree(destination)):
        if stat.S_ISDIR(info.st_mode):
            sync_directory(destination / name)
    sync_directory(destination)


def set_state(destination, phase, manifest_sha256):
    state = {"format": "juddges-offsite-restore-v1", "phase": phase, "manifest_sha256": manifest_sha256}
    write_json(destination / "restore-state.json", state, replace=(destination / "restore-state.json").exists())
    return state


def restore(manifest_path, manifest_sha256, bundle, destination, pg_image, meili_image, reserve_bytes=RESERVE):
    manifest = load_manifest(manifest_path, manifest_sha256)
    require((image_ref(pg_image), image_ref(meili_image)) == (manifest["postgres"]["image"], manifest["meili"]["image"]), "requested images differ from seed")
    destination = checked_path(destination, must_exist=False)
    require(not destination.exists(), "destination already exists; choose a new path")
    verify_bundle(manifest, bundle)
    positive(reserve_bytes, "space reserve", zero=True)
    needed = manifest["postgres"]["logical_bytes"] + manifest["meili"]["logical_bytes"] + manifest["meili"]["stream"]["bytes"] + reserve_bytes
    require(shutil.disk_usage(destination.parent).free >= needed, "insufficient free space for extracted data, native snapshot and reserve")
    if os.geteuid() != 0:
        require(all((item["uid"], item["gid"]) == (os.geteuid(), os.getegid())
                    for item in (manifest["postgres"], manifest["meili"])), "restore needs exact owners; run locally as root")
    destination = new_directory(destination)
    set_state(destination, "extracting", manifest_sha256)
    try:
        with regular_open(manifest_path) as source, open(destination / "manifest.json", "xb") as target:
            os.chmod(destination / "manifest.json", 0o600)
            shutil.copyfileobj(source, target, CHUNK)
            target.flush()
            os.fsync(target.fileno())
        require(file_hash(destination / "manifest.json") == manifest_sha256, "manifest changed during restore")
        for name in ("postgres", "meili", "staging"):
            (destination / name).mkdir(mode=0o700)
        for name in ("postgres", "meili"):
            owner(destination / name, manifest[name]["uid"], manifest[name]["gid"])
        with io.BufferedReader(JoinedParts(bundle, manifest["postgres"]["stream"])) as source:
            extract_pg(source, destination / "postgres", manifest["postgres"])
        snapshot = destination / "staging/data.ms.snapshot"
        with io.BufferedReader(JoinedParts(bundle, manifest["meili"]["stream"])) as source, open(snapshot, "xb") as target:
            os.chmod(snapshot, 0o600)
            shutil.copyfileobj(source, target, CHUNK)
        owner(snapshot, manifest["meili"]["uid"], manifest["meili"]["gid"])
        with regular_open(snapshot) as persisted:
            os.fsync(persisted.fileno())
        sync_directory(destination / "staging")
        sync_directory(destination / "meili")
        return set_state(destination, "restored", manifest_sha256)
    except Exception as exc:
        set_state(destination, "failed", manifest_sha256)
        raise SeedError("restore failed; destination is incomplete and must not be used") from exc


class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        require(urllib.parse.urlsplit(new_url).scheme == "https", "insecure artifact redirect")
        return super().redirect_request(request, fp, code, message, headers, new_url)


def download(manifest_path, manifest_sha256, base_url, directory, reserve_bytes=RESERVE):
    manifest = load_manifest(manifest_path, manifest_sha256)
    parsed = urllib.parse.urlsplit(base_url)
    require(parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password
            and not parsed.query and not parsed.fragment, "public HTTPS base URL required")
    directory = checked_path(directory, must_exist=False)
    if not directory.exists():
        directory = new_directory(directory)
    require(directory.is_dir(), "download destination must be a directory")
    parts = [part for name in ("postgres", "meili") for part in manifest[name]["stream"]["parts"]]
    needed = sum(part["bytes"] for part in parts if not (directory / part["name"]).exists()) + positive(reserve_bytes, "space reserve", zero=True)
    require(shutil.disk_usage(directory).free >= needed, "insufficient space for download and reserve")
    opener = urllib.request.build_opener(HTTPSOnly())
    for part in parts:
        target = directory / part["name"]
        if target.exists() or target.is_symlink():
            require(target.stat().st_size == part["bytes"] and file_hash(target) == part["sha256"], "existing download differs; refusing overwrite")
            continue
        temporary = directory / (part["name"] + ".partial")
        h, size = hashlib.sha256(), 0
        fd = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            with os.fdopen(fd, "wb") as output, opener.open(base_url.rstrip("/") + "/" + part["name"], timeout=60) as source:
                require(source.status == 200 and urllib.parse.urlsplit(source.url).scheme == "https", "invalid artifact response")
                while True:
                    data = source.read(CHUNK)
                    if not data:
                        break
                    size += len(data)
                    require(size <= part["bytes"], "oversized artifact response")
                    h.update(data)
                    output.write(data)
                output.flush()
                os.fsync(output.fileno())
            require(size == part["bytes"] and h.hexdigest() == part["sha256"], "download checksum mismatch")
            os.link(str(temporary), str(target))
            temporary.unlink()
        except Exception as exc:
            # Retain this owned partial for inspection; never silently replace it.
            raise SeedError("download failed; verified earlier parts are reusable") from exc
    verify_bundle(manifest, directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    packing = subs.add_parser("pack")
    for key in ("pgdata", "snapshot", "audit", "meili-receipt", "output", "pg-image", "meili-image", "source-revision", "fresh-builder-id"):
        packing.add_argument("--" + key, required=True)
    packing.add_argument("--part-bytes", type=int, default=PART_BYTES)
    for name in ("verify", "restore", "download"):
        sub = subs.add_parser(name)
        sub.add_argument("--manifest", required=True)
        sub.add_argument("--manifest-sha256", required=True)
        if name != "download":
            sub.add_argument("--bundle", required=True)
        if name == "restore":
            for key in ("destination", "pg-image", "meili-image"):
                sub.add_argument("--" + key, required=True)
        if name == "download":
            sub.add_argument("--base-url", required=True)
            sub.add_argument("--directory", required=True)
        if name != "verify":
            sub.add_argument("--reserve-bytes", type=int, default=RESERVE)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "pack":
            args["audit"] = read_json(args["audit"])
            args["meili_receipt"] = read_json(args["meili_receipt"])
            pack(**args)
            print("Bundle written; manifest SHA256: " + file_hash(Path(args["output"]) / "manifest.json"))
        else:
            args["manifest_path"] = args.pop("manifest")
            if command == "verify":
                verify_bundle(load_manifest(args["manifest_path"], args["manifest_sha256"]), args["bundle"])
            else:
                globals()[command](**args)
            print(command + " complete")
    except (SeedError, OSError, tarfile.TarError, EOFError) as exc:
        print("Offsite operation failed: " + (str(exc) if isinstance(exc, SeedError) else type(exc).__name__), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
