#!/usr/bin/env python3
"""Hosted-runner ONLY: exercise the offsite boundary with two synthetic documents.

No corpus download, model request, seed publication, NAS or GCP access. Upload
only --report; the private working directory contains disposable credentials.
"""

import argparse
import contextlib
import importlib.util
import ipaddress
import json
import os
import re
import socket
import socketserver
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import meili_snapshot
import runtime
import seed

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMPONENTS = ("postgres", "auth", "postgrest", "gateway", "meilisearch", "backend")
SERVICE_IMAGES = {"juddges-postgres": "postgres", "migrate": "postgres", "auth": "auth",
                  "postgrest": "postgrest", "juddges-gateway": "gateway", "meilisearch": "meilisearch",
                  "backend": "backend", "worker": "backend"}
VECTOR = "[" + ",".join(["0.6", "0.8"] + ["0"] * 766) + "]"
CATALOG_SQL = """
SELECT jsonb_build_object(
  'ledger',(SELECT jsonb_agg(jsonb_build_object('name',name,'sha',sha) ORDER BY name) FROM juddges_deploy.migrations),
  'indexes',(SELECT jsonb_agg(jsonb_build_object('name',ic.relname,'method',am.amname,
      'oid',ic.oid::bigint,'filenode',pg_relation_filenode(ic.oid)::bigint,'valid',i.indisvalid)
      ORDER BY ic.relname)
    FROM pg_index i JOIN pg_class ic ON ic.oid=i.indexrelid
      JOIN pg_class tc ON tc.oid=i.indrelid JOIN pg_namespace n ON n.oid=tc.relnamespace
      JOIN pg_am am ON am.oid=ic.relam
    WHERE n.nspname='public' AND tc.relname IN ('judgments','document_chunks') AND am.amname IN ('hnsw','gin')),
  'auth_users',(SELECT count(*) FROM auth.users),
  'ready',(SELECT ready FROM juddges_corpus.profile WHERE singleton),
  'vector_query_ids',(SELECT jsonb_agg(source_id ORDER BY source_id) FROM
    (SELECT source_id FROM public.judgments ORDER BY embedding <=> '%s'::halfvec,source_id LIMIT 2) q)
)
""" % VECTOR


class Commands:
    """Real subprocess execution; retain useful diagnostics after local-key redaction."""
    def __init__(self):
        self.secrets = set()
        self.phase = "preflight"

    def redact(self, text):
        for value in sorted(self.secrets, key=len, reverse=True):
            if value:
                text = text.replace(value, "[redacted]")
        text = re.sub(r"SCRAM-SHA-256\$[^\s'\"]+", "[verifier redacted]", text)
        return text

    def step(self, phase):
        self.phase = phase
        print("offsite synthetic pilot: " + phase, flush=True)

    def run(self, args, input_text=None, env=None, timeout=180):
        try:
            result = subprocess.run(args, input=input_text, env=env, cwd=str(ROOT), text=True,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise seed.SeedError("pilot command could not complete during " + self.phase) from exc
        if result.returncode:
            detail = self.redact(result.stderr or result.stdout)[-6000:]
            raise seed.SeedError("pilot command failed during " + self.phase + ": " + detail)
        return result.stdout


def validate_images(manifest, overrides, source_revision):
    seed.require(re.fullmatch(r"[0-9a-f]{40}", source_revision)
                 and manifest.get("source_sha") == source_revision, "pilot source and tested image source differ")
    images = manifest.get("images", {})
    seed.require(set(images) == set(COMPONENTS), "complete tested-image manifest required")
    for image in images.values():
        seed.image_ref(image)
    services = overrides.get("services", {})
    seed.require(set(services) == set(SERVICE_IMAGES), "unexpected image override services")
    for service, component in SERVICE_IMAGES.items():
        seed.require(services[service] == {"image": images[component]}, "tested image override mismatch")
    return images


def loopback_override(work):
    return {"services": {
        "juddges-postgres": {"restart": "no",
            "environment": {"POSTGRES_INITDB_ARGS": "--auth-host=scram-sha-256 --data-checksums"}},
        "meilisearch": {"restart": "no",
            "command": ["meilisearch", "--snapshot-dir", "/snapshots"],
            "volumes": [{"type": "bind", "source": str(work / "snapshots"), "target": "/snapshots",
                         "bind": {"create_host_path": False}}]}},
        "networks": {"private": {"internal": True}}}


def builder_address(commands, compose, project, service):
    container = commands.run(compose + ["ps", "--quiet", "--no-trunc", service]).strip()
    seed.require(re.fullmatch(r"[0-9a-f]{64}", container), "expected one running pilot container for " + service)
    networks = json.loads(commands.run(["docker", "inspect", "--type", "container",
                                        "--format", "{{json .NetworkSettings.Networks}}", container]))
    address = networks.get(project + "_private", {}).get("IPAddress")
    try:
        return str(ipaddress.IPv4Address(address))
    except ipaddress.AddressValueError as exc:
        raise seed.SeedError("pilot private bridge has no IPv4 address for " + service) from exc


@contextlib.contextmanager
def loopback_listener(target):
    """Forward from host loopback to an internal bridge without giving it a gateway."""
    active = set()
    lock = threading.Lock()
    stopping = False

    def forward(source, destination):
        try:
            while chunk := source.recv(65536):
                destination.sendall(chunk)
            destination.shutdown(socket.SHUT_WR)
        except OSError:
            # Wake the other direction and surface the failure to the client.
            for connection in (source, destination):
                with contextlib.suppress(OSError):
                    connection.shutdown(socket.SHUT_RDWR)

    class Relay(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                upstream = socket.create_connection(target, timeout=5)
            except OSError:
                return
            with upstream:
                upstream.settimeout(None)
                peers = (self.request, upstream)
                with lock:
                    if stopping:
                        return
                    active.update(peers)
                try:
                    download = threading.Thread(target=forward, args=(upstream, self.request))
                    download.start()
                    try:
                        forward(self.request, upstream)
                    finally:
                        download.join()
                finally:
                    with lock:
                        active.difference_update(peers)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Relay) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server.server_address
        finally:
            server.shutdown()
            with lock:
                stopping = True
                for connection in active:
                    with contextlib.suppress(OSError):
                        connection.shutdown(socket.SHUT_RDWR)
            thread.join()


def synthetic_fixture(directory):
    """The existing test publisher writes LocalStore only; no model is called."""
    from scripts.corpus.load import read_catalog
    spec = importlib.util.spec_from_file_location("offsite_pilot_fixture", ROOT / "tests/deployment/test_corpus_loader.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)

    def mark_synthetic(row):
        marker = "synalpha" if row["source_id"].endswith("00") else "synbeta"
        row["full_text"] = "SYNTHETIC OFFSITE FIXTURE " + marker + ". Żółw i test zachowania indeksu. " * 4
        row["case_number"] = "SYNTHETIC-OFFSITE"
        row["court_name"] = "Synthetic integration fixture"
        row["metadata"] = seed.canonical({"synthetic": True, "marker": marker, "judgment_id": row["source_id"]})

    store, tag, descriptor, raw = fixture.publish(directory, units=2, mutate_document=mark_synthetic)
    catalog = read_catalog(store, tag, descriptor["sha256"], directory / "verified")
    return store, catalog, raw


def environment_file(path):
    values = {}
    with seed.regular_open(path) as source:
        for line in source.read().decode().splitlines():
            if line and not line.startswith("#"):
                name, value = line.split("=", 1)
                values[name] = value
    return values


def register_secrets(commands, values):
    commands.secrets.update(value for name, value in values.items()
                            if any(part in name for part in ("PASSWORD", "SECRET", "KEY", "_DB_URL", "REDIS_URL")))


def prepare_pg_directory(commands, path, image):
    path = seed.checked_path(path)
    seed.require(path.is_dir() and not any(path.iterdir()), "pilot PostgreSQL directory must be empty")
    identity = commands.run(["docker", "run", "--rm", "--pull=never", "--platform", "linux/amd64",
                             "--network", "none", "--read-only", "--log-driver", "none", "--user", "postgres",
                             "--entrypoint", "sh", image, "-ec", "id -u; id -g"]).strip()
    seed.require(re.fullmatch(r"[1-9][0-9]*\n[1-9][0-9]*", identity), "invalid PostgreSQL image user or group")
    uid, gid = map(int, identity.splitlines())
    # The upstream entrypoint changes the owner of PGDATA but preserves its group.
    os.chown(path, uid, gid, follow_symlinks=False)


def pg_socket_sql(commands, path, image, sql, extra_env=None):
    args = ["docker", "run", "--rm", "-i", "--pull=never", "--platform", "linux/amd64",
            "--network", "none", "--read-only", "--log-driver", "none", "--user", "postgres",
            "--cpus", "1", "--memory", "256m", "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m",
            "--mount", "type=bind,source=%s,target=/pgdata" % path]
    env = dict(os.environ)
    for name, value in (extra_env or {}).items():
        args += ["--env", name]
        env[name] = value
    args += ["--entrypoint", "sh", image, "-ec", runtime.PG_START]
    return commands.run(args, input_text=sql, env=env, timeout=240)


def restored_meili_query(commands, destination, image, key, name):
    env = dict(os.environ, MEILI_MASTER_KEY=key)
    commands.run(["docker", "run", "--detach", "--init", "--name", name, "--pull=never", "--platform", "linux/amd64",
                  "--network", "none", "--read-only", "--log-driver", "none", "--user", "1000:1000",
                  "--cpus", "1", "--memory", "1g", "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                  "--env", "MEILI_MASTER_KEY", "--env", "MEILI_NO_ANALYTICS=true",
                  "--mount", "type=bind,source=%s,target=/meili_data" % (destination / "meili"),
                  "--entrypoint", "meilisearch", image, "--db-path", "/meili_data/data.ms", "--env", "production"], env=env)
    try:
        deadline = time.monotonic() + 120
        while True:
            seed.require(runtime.container_state(name).get("Running"), "restored query service stopped")
            try:
                if runtime.meili_json(name, "/health", key).get("status") == "available":
                    break
            except seed.SeedError:
                pass
            seed.require(time.monotonic() < deadline, "restored Meili query startup timeout")
            time.sleep(1)
        result = runtime.meili_json(name, "/indexes/judgments/search?q=synalpha&limit=2", key)
        hits = result.get("hits", [])
        seed.require(len(hits) == 1 and hits[0].get("metadata", {}).get("synthetic") is True
                     and hits[0]["metadata"]["marker"] == "synalpha", "known synthetic Meili query failed")
        commands.run(["docker", "stop", "--time", "60", name], timeout=90)
        state = runtime.container_state(name)
        seed.require(state.get("ExitCode") in (0, 143) and not state.get("OOMKilled"), "restored query service did not stop normally")
        return [hit["source_id"] for hit in hits]
    finally:
        commands.run(["docker", "rm", "--force", name], timeout=90)


def run_pilot(work, image_manifest, image_overrides, source_revision, report):
    seed.require(os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted",
                 "this synthetic pilot is restricted to a disposable GitHub-hosted runner")
    seed.require(os.geteuid() == 0, "pilot needs local root for exact volume ownership; run the selected Python through sudo")
    work = seed.checked_path(work, must_exist=False)
    report = seed.checked_path(report, must_exist=False)
    seed.require(ROOT not in work.parents and work not in report.parents and not report.exists(), "private work must be outside the checkout and report must be a new separate file")
    manifest = seed.read_json(image_manifest)
    images = validate_images(manifest, seed.read_json(image_overrides), source_revision)
    commands = Commands()
    seed.require(commands.run(["git", "rev-parse", "HEAD"]).strip() == source_revision, "pilot checkout differs from the exact image source")
    work = seed.new_directory(work)
    project = "juddgesoffsite" + uuid.uuid4().hex[:12]
    network = project + "-tunnel"
    builder_id = str(uuid.uuid4())
    result = {"format": "juddges-offsite-synthetic-pilot-v1", "synthetic": True,
              "source_revision": source_revision, "image_manifest_sha256": seed.file_hash(image_manifest),
              "images": images, "embedding_source": "fixed deterministic test vectors; no model requests",
              "not_evidence_of": ["full-corpus completion", "E5 model quality or throughput", "NAS deployment", "Btrfs behavior"],
              "outcome": "failed"}
    previous_runtime_command = runtime.run_command
    # This runner executes every Docker command for real and redacts only its
    # known locally generated CI credentials in failure diagnostics.
    runtime.run_command = commands.run
    compose, network_created, failure = None, False, None
    listeners = contextlib.ExitStack()
    try:
        commands.step("create fresh isolated fixture stack")
        seed.write_json(work / "fresh-builder.json", {"fresh_builder_id": builder_id,
                        "new_empty_directory": True, "synthetic": True})
        receipts = {name.upper() + "_DIGEST": image.split("@", 1)[1] for name, image in images.items()}
        seed.write_json(work / "image-receipts.json", receipts)
        commands.run([sys.executable, str(ROOT / "deploy/synology/tests/ci_env.py"), str(work / "builder"), str(work / "image-receipts.json")],
                     env=dict(os.environ, GITHUB_SHA=source_revision))
        envfile = work / "builder/.env"
        values = environment_file(envfile)
        register_secrets(commands, values)
        values["TUNNEL_NETWORK"] = network
        envfile.write_text("".join(name + "=" + value + "\n" for name, value in values.items()))
        prepare_pg_directory(commands, work / "builder/pg", images["postgres"])
        os.chown(work / "builder/meili", 1000, 1000)
        (work / "snapshots").mkdir(mode=0o700)
        os.chown(work / "snapshots", 1000, 1000)
        seed.write_json(work / "loopback.json", loopback_override(work))
        compose = ["docker", "compose", "-p", project, "--env-file", str(envfile),
                   "-f", str(ROOT / "deploy/synology/compose.yaml"), "-f", str(seed.checked_path(image_overrides)),
                   "-f", str(work / "loopback.json")]
        commands.run(["docker", "network", "create", "--internal", network])
        network_created = True
        commands.run(compose + ["config", "--quiet"])
        commands.run(compose + ["up", "-d", "--wait", "--wait-timeout", "300", "--pull", "never",
                                "juddges-postgres", "auth", "meilisearch"], timeout=360)
        commands.run(compose + ["run", "--rm", "--no-deps", "--pull", "never", "migrate"], timeout=360)
        # Docker cannot publish ports for containers attached only to internal networks.
        pg_target = builder_address(commands, compose, project, "juddges-postgres")
        meili_target = builder_address(commands, compose, project, "meilisearch")
        pg_host, pg_port = listeners.enter_context(loopback_listener((pg_target, 5432)))
        meili_host, meili_port = listeners.enter_context(loopback_listener((meili_target, 7700)))
        meili_url = f"http://{meili_host}:{meili_port}"

        commands.step("load and finalize two explicitly synthetic public documents")
        import psycopg
        from scripts.corpus.load import CorpusLoader, MeiliClient
        from scripts.corpus.finalize import finalize
        store, catalog, raw = synthetic_fixture(work / "fixture")
        with psycopg.connect(host=pg_host, hostaddr=pg_host, port=pg_port, dbname="postgres",
                             user="juddges_loader", password=values["CORPUS_DATABASE_PASSWORD"], autocommit=True) as conn, \
             contextlib.closing(MeiliClient.for_offsite(meili_url, values["MEILI_MASTER_KEY"])) as meili, \
             CorpusLoader(conn, store, catalog, meili=meili) as loader:
            loader.begin_run()
            for unit in raw["units"]:
                seed.require(loader.load_part(unit["unit_id"]) == "loaded", "synthetic fixture was not freshly loaded")
            seed.require(finalize(loader, offsite=True, parallel_workers=0, maintenance_memory_mb=32,
                                  max_seconds=300) == "ready", "synthetic offsite finalizer did not finish")
            settings_hash = seed.digest(meili.request("GET", "indexes/judgments/settings"))
        with psycopg.connect(host=pg_host, hostaddr=pg_host, port=pg_port, dbname="postgres",
                             user="postgres", password=values["POSTGRES_PASSWORD"], autocommit=True) as conn:
            before = conn.execute(CATALOG_SQL).fetchone()[0]
        seed.require(before["auth_users"] == 0 and before["ready"] is True
                     and len(before["vector_query_ids"]) == 2
                     and {item["method"] for item in before["indexes"]} == {"hnsw", "gin"}
                     and all(item["valid"] for item in before["indexes"]), "fresh synthetic database was not ready")

        commands.step("seal fresh PostgreSQL and capture native Meili snapshot")
        commands.run(compose + ["stop", "--timeout", "120", "auth", "juddges-postgres"], timeout=180)
        audit_text = pg_socket_sql(commands, work / "builder/pg", images["postgres"],
                                   (ROOT / "deploy/offsite/seal_public_seed.sql").read_text(),
                                   {"OFFSITE_FRESH_BUILDER_ID": builder_id})
        audit = json.loads(audit_text)
        seed.write_json(work / "pg-audit.json", audit)
        keyfile = work / "builder-meili-key"
        with os.fdopen(os.open(keyfile, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as key:
            key.write(values["MEILI_MASTER_KEY"])
        snapshot_receipt = meili_snapshot.capture(meili_url, keyfile, work / "builder/meili/data.ms",
                work / "snapshots/data.ms.snapshot", work / "meili-receipt.json", raw["config_hash"], raw["documents"], settings_hash, timeout=120)
        commands.run(compose + ["stop", "--timeout", "120", "meilisearch"], timeout=180)
        listeners.close()

        commands.step("pack and restore whole volumes into a second new directory")
        bundle = work / "bundle"
        bundle_manifest = seed.pack(work / "builder/pg", work / "snapshots/data.ms.snapshot", audit, snapshot_receipt,
                                  bundle, images["postgres"], images["meilisearch"], source_revision, builder_id,
                                  part_bytes=1024 * 1024)
        seed.require(bundle_manifest["postgres"]["control"]["data_checksum_version"] == "1", "pilot initdb did not enable page checksums")
        manifest_sha = seed.file_hash(bundle / "manifest.json")
        destination = work / "restored"
        seed.restore(bundle / "manifest.json", manifest_sha, bundle, destination, images["postgres"], images["meilisearch"],
                     reserve_bytes=256 * 1024**2)
        commands.run([sys.executable, str(ROOT / "deploy/synology/credentials.py"), str(work / "target.env")])
        target_values = environment_file(work / "target.env")
        register_secrets(commands, target_values)
        commands.step("activate using fresh target credentials and native snapshot import")
        runtime.activate(destination, manifest_sha, work / "target.env", images["postgres"], images["meilisearch"], import_timeout=300)

        commands.step("verify preserved physical indexes, ledger and two synthetic queries")
        after = json.loads(pg_socket_sql(commands, destination / "postgres", images["postgres"],
            "\\set ON_ERROR_STOP on\n\\pset format unaligned\n\\pset tuples_only on\n" + CATALOG_SQL + ";\n"))
        seed.require(before == after, "migration ledger, physical index OIDs/filenodes or known vector query changed after restore")
        meili_hits = restored_meili_query(commands, destination, images["meilisearch"], target_values["MEILI_MASTER_KEY"], project + "-query")
        seed.require(runtime.read_control(destination / "postgres", images["postgres"])["state"] == "shut down", "pilot PostgreSQL did not stop cleanly")
        result.update(outcome="success", config_hash=raw["config_hash"], catalog_sha256=catalog.sha256,
                      manifest_sha256=manifest_sha, documents=raw["documents"], chunks=raw["chunks"],
                      migration_ledger_sha256=seed.digest(after["ledger"]), preserved_indexes=after["indexes"],
                      pg_vector_query_ids=after["vector_query_ids"], meili_query_ids=meili_hits,
                      restored_state=seed.read_json(destination / "restore-state.json")["phase"],
                      bundle_bytes={name: bundle_manifest[name]["stream"]["bytes"] for name in ("postgres", "meili")})
    except Exception as exc:
        failure = exc
        result.update(phase=commands.phase, error_type=type(exc).__name__, error=commands.redact(str(exc))[-6000:])
    finally:
        commands.step("remove only this pilot's disposable containers and network")
        try:
            listeners.close()
        except (OSError, RuntimeError) as exc:
            failure = failure or exc
            result.setdefault("cleanup_errors", []).append(commands.redact(str(exc))[-1000:])
        for command in ([compose + ["down", "--volumes", "--remove-orphans", "--timeout", "60"]] if compose else []) + \
                       ([["docker", "network", "rm", network]] if network_created else []):
            try:
                commands.run(command, timeout=120)
            except Exception as exc:
                failure = failure or exc
                result.setdefault("cleanup_errors", []).append(commands.redact(str(exc))[-1000:])
        runtime.run_command = previous_runtime_command
        if failure is not None:
            result["outcome"] = "failed"
        seed.write_json(report, result)
        # This explicitly sanitized report is the only uploadable output; make
        # it readable by the unprivileged Actions artifact step after sudo.
        os.chmod(report, 0o644)
    if failure is not None:
        raise seed.SeedError("synthetic pilot failed; inspect the sanitized report") from failure
    print("Synthetic offsite pilot passed. Upload only its sanitized report.", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "image-manifest", "image-overrides", "source-revision", "report"):
        parser.add_argument("--" + key, required=True)
    try:
        os.umask(0o077)
        run_pilot(**vars(parser.parse_args(argv)))
        return 0
    except (seed.SeedError, OSError) as exc:
        print(str(exc) if isinstance(exc, seed.SeedError) else "pilot local filesystem failure", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
