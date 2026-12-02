#!/usr/bin/env python3
"""Short, isolated activation of a newly restored public seed. No index builds."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

from seed import (SeedError, canonical, check_pg, checked_path, digest, file_hash,
                  image_ref, load_manifest, read_json, regular_open, require, set_state)

SECRET_NAMES = ("POSTGRES_PASSWORD", "AUTH_DB_PASSWORD", "PGRST_DB_PASSWORD",
                "RUNTIME_DB_PASSWORD", "CORPUS_DATABASE_PASSWORD", "MEILI_MASTER_KEY")
HERE = Path(__file__).resolve().parent
PG_START = r"""
set -eu
printf 'local all postgres peer\nlocal all all reject\nhost all all 0.0.0.0/0 reject\nhost all all ::0/0 reject\n' > /tmp/pg_hba.conf
trap 'pg_ctl -D /pgdata -m fast -w -t 60 stop >/dev/null 2>&1 || true' EXIT
pg_ctl -D /pgdata -w -t 60 -o "-c listen_addresses='' -c unix_socket_directories=/tmp -c hba_file=/tmp/pg_hba.conf -c autovacuum=off -c archive_mode=off -c shared_buffers=64MB -c max_connections=10 -c work_mem=4MB -c maintenance_work_mem=16MB -c max_parallel_workers=0 -c password_encryption=scram-sha-256 -c logging_collector=off -c log_statement=none -c log_min_error_statement=panic -c log_min_messages=panic -c log_connections=off -c log_disconnections=off" start >/dev/null
psql -X -q -v ON_ERROR_STOP=1 -h /tmp -U postgres -d postgres
pg_ctl -D /pgdata -m fast -w -t 60 stop >/dev/null
trap - EXIT
"""


def run_command(args, input_text=None, env=None, timeout=180):
    try:
        result = subprocess.run(args, input=input_text, env=env, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SeedError("isolated container command could not complete") from exc
    require(result.returncode == 0, "isolated container command failed (output withheld)")
    return result.stdout


def inspect_image(image):
    image_ref(image)
    platform = run_command(["docker", "image", "inspect", "--format", "{{.Os}}/{{.Architecture}}", image])
    require(platform.strip() == "linux/amd64", "exact image must already exist locally as linux/amd64")


def read_control(root, image):
    root = checked_path(root)
    inspect_image(image)
    report = run_command(["docker", "run", "--rm", "--pull=never", "--platform", "linux/amd64",
                          "--network", "none", "--read-only", "--log-driver", "none", "--user", "postgres",
                          "--env", "LC_ALL=C", "--mount", "type=bind,source=%s,target=/pgdata,readonly" % root,
                          "--entrypoint", "pg_controldata", image, "/pgdata"])
    parsed = dict(line.split(":", 1) for line in report.splitlines() if ":" in line)
    keys = {"state": "Database cluster state", "system_identifier": "Database system identifier",
            "data_checksum_version": "Data page checksum version", "catalog_version_number": "Catalog version number"}
    require(all(key in parsed for key in keys.values()), "malformed pg_controldata report")
    return {name: parsed[key].strip() for name, key in keys.items()}


def read_credentials(path):
    with regular_open(path) as source:
        require(os.fstat(source.fileno()).st_mode & 0o077 == 0, "local credential file must be private (0600)")
        raw = source.read(64 * 1024 + 1)
    require(len(raw) <= 64 * 1024, "credential file is too large")
    values = {}
    try:
        for line in raw.decode("utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            name, separator, value = line.partition("=")
            require(separator, "invalid local environment file")
            if name in SECRET_NAMES:
                require(name not in values and re.fullmatch(r"[A-Za-z0-9_-]{32,160}", value), "invalid or duplicate local password")
                values[name] = value
    except UnicodeError as exc:
        raise SeedError("invalid local environment file") from exc
    require(set(values) == set(SECRET_NAMES) and len(set(values.values())) == len(SECRET_NAMES), "complete, distinct fresh local passwords are required")
    return values


def bootstrap_postgres(destination, manifest, values):
    image = manifest["postgres"]["image"]
    inspect_image(image)
    env = dict(os.environ)
    env.update({name: values[name] for name in SECRET_NAMES if name != "MEILI_MASTER_KEY"})
    env.update(OFFSITE_CONFIG_HASH=manifest["audit"]["config_hash"],
               OFFSITE_CATALOG_SHA256=manifest["audit"]["catalog_sha256"],
               OFFSITE_LEDGER_JSON=canonical(manifest["audit"]["migrations"]))
    args = ["docker", "run", "--rm", "-i", "--pull=never", "--platform", "linux/amd64",
            "--network", "none", "--read-only", "--log-driver", "none", "--user", "postgres",
            "--cpus", "1", "--memory", "256m", "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m",
            "--mount", "type=bind,source=%s,target=/pgdata" % (destination / "postgres")]
    for name in (*SECRET_NAMES[:-1], "OFFSITE_CONFIG_HASH", "OFFSITE_CATALOG_SHA256", "OFFSITE_LEDGER_JSON"):
        args += ["--env", name]
    args += ["--entrypoint", "sh", image, "-ec", PG_START]
    run_command(args, input_text=(HERE / "bootstrap_restored.sql").read_text(), env=env, timeout=240)


def container_state(name):
    try:
        state = json.loads(run_command(["docker", "inspect", "--format", "{{json .State}}", name]))
    except (ValueError, TypeError) as exc:
        raise SeedError("invalid isolated Meili container state") from exc
    require(isinstance(state, dict), "invalid isolated Meili container state")
    return state


def meili_json(name, route, key):
    # curl receives the header via stdin, not an argv containing the master key.
    config = 'url = "http://127.0.0.1:7700' + route + '"\nheader = "Authorization: Bearer ' + key + '"\n'
    try:
        return json.loads(run_command(["docker", "exec", "-i", name, "curl", "--fail", "--silent",
                                       "--show-error", "--max-time", "10", "--config", "-"], input_text=config, timeout=20))
    except (ValueError, TypeError) as exc:
        raise SeedError("invalid isolated Meili metadata response") from exc


def import_meili(destination, manifest, values, timeout=21600):
    image = manifest["meili"]["image"]
    inspect_image(image)
    require(not any((destination / "meili").iterdir()), "Meili target must be empty before native import")
    name = "juddges-seed-" + uuid.uuid4().hex
    env = dict(os.environ, MEILI_MASTER_KEY=values["MEILI_MASTER_KEY"])
    args = ["docker", "run", "--detach", "--init", "--name", name, "--pull=never", "--platform", "linux/amd64",
            "--network", "none", "--read-only", "--log-driver", "none", "--user", "1000:1000",
            "--cpus", "1", "--memory", "1g", "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
            "--env", "MEILI_MASTER_KEY", "--env", "MEILI_NO_ANALYTICS=true",
            "--mount", "type=bind,source=%s,target=/meili_data" % (destination / "meili"),
            "--mount", "type=bind,source=%s,target=/seed.snapshot,readonly" % (destination / "staging/data.ms.snapshot"),
            "--entrypoint", "meilisearch", image,
            "--db-path", "/meili_data/data.ms", "--import-snapshot", "/seed.snapshot",
            "--http-addr", "127.0.0.1:7700", "--env", "production",
            "--max-indexing-threads", "1"]
    run_command(args, env=env)
    try:
        deadline = time.monotonic() + timeout
        while True:
            state = container_state(name)
            require(state.get("Running") is True and not state.get("OOMKilled"), "native Meili import stopped before readiness")
            try:
                health = json.loads(run_command(["docker", "exec", name, "curl", "--fail", "--silent",
                                                "--max-time", "5", "http://127.0.0.1:7700/health"], timeout=10))
                if health.get("status") == "available":
                    break
            except (SeedError, ValueError, TypeError):
                pass
            require(time.monotonic() < deadline, "native Meili import deadline exceeded")
            time.sleep(min(2, max(0, deadline - time.monotonic())))
        key, receipt = values["MEILI_MASTER_KEY"], manifest["meili"]["receipt"]
        require(meili_json(name, "/version", key).get("pkgVersion") == receipt["version"], "restored Meili version mismatch")
        require(digest(meili_json(name, "/indexes/judgments/settings", key)) == receipt["settings_sha256"], "restored Meili settings mismatch")
        stats = meili_json(name, "/indexes/judgments/stats", key)
        require(stats.get("numberOfDocuments") == receipt["documents"] and stats.get("isIndexing") is False, "restored Meili metadata mismatch")
        require(meili_json(name, "/tasks?statuses=enqueued,processing&limit=1", key).get("total") == 0, "restored Meili has pending work")
        run_command(["docker", "stop", "--time", "60", name], timeout=90)
        state = container_state(name)
        require(state.get("Running") is False and not state.get("OOMKilled")
                and state.get("ExitCode") in (0, 143), "Meili did not stop with normal SIGTERM semantics")
        require((destination / "meili/data.ms").is_dir(), "native Meili database was not materialized")
    finally:
        # This random name was created above by this invocation, never an app container.
        run_command(["docker", "rm", "--force", name], timeout=90)


def activate(destination, manifest_sha256, credentials, pg_image, meili_image, import_timeout=21600):
    destination = checked_path(destination)
    manifest = load_manifest(destination / "manifest.json", manifest_sha256)
    state = read_json(destination / "restore-state.json")
    require(state.get("format") == "juddges-offsite-restore-v1" and state.get("phase") == "restored"
            and state.get("manifest_sha256") == manifest_sha256, "only a completed, unactivated new restore can be bootstrapped")
    require((image_ref(pg_image), image_ref(meili_image)) == (manifest["postgres"]["image"], manifest["meili"]["image"]), "requested images differ from seed")
    values = read_credentials(credentials)
    check_pg(destination / "postgres")
    require(file_hash(destination / "postgres/global/pg_control") == manifest["postgres"]["control_sha256"], "restored control file changed before activation")
    require(file_hash(destination / "staging/data.ms.snapshot") == manifest["meili"]["stream"]["sha256"], "staged native snapshot changed")
    require(not any((destination / "meili").iterdir()), "Meili target is not empty")
    require(read_control(destination / "postgres", pg_image) == manifest["postgres"]["control"], "actual restored PostgreSQL control state mismatch")
    lock = destination / "activation.lock"
    try:
        fd = os.open(str(lock), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except OSError as exc:
        raise SeedError("activation lock exists or cannot be created") from exc
    os.close(fd)
    started = False
    step = "restore-state recheck"
    try:
        require(read_json(destination / "restore-state.json") == state,
                "restore state changed while activation was preparing")
        started = True
        step = "PostgreSQL bootstrap"
        set_state(destination, "bootstrapping", manifest_sha256)
        bootstrap_postgres(destination, manifest, values)
        step = "PostgreSQL shutdown verification"
        control = read_control(destination / "postgres", pg_image)
        require(control["state"] == "shut down" and control["system_identifier"] == manifest["audit"]["system_identifier"], "PostgreSQL bootstrap did not stop cleanly")
        step = "Meili native import and shutdown"
        import_meili(destination, manifest, values, timeout=import_timeout)
        step = "recording readiness"
        return set_state(destination, "ready", manifest_sha256)
    except Exception:
        if started:
            set_state(destination, "failed", manifest_sha256)
        raise SeedError(f"activation failed during {step}; this destination must not be used or retried in place") from None
    finally:
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("destination", "manifest-sha256", "credentials", "pg-image", "meili-image"):
        parser.add_argument("--" + key, required=True)
    parser.add_argument("--import-timeout", type=int, default=21600)
    try:
        activate(**vars(parser.parse_args(argv)))
        print("New seed ready; both isolated services are stopped. Compose paths were not changed.")
        return 0
    except (SeedError, OSError) as exc:
        print("Activation failed: " + (str(exc) if isinstance(exc, SeedError) else type(exc).__name__), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
