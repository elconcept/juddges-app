"""Launch maintenance in the existing PG container and poll for a bounded time.

The detached psql process survives an Actions timeout and holds the same global
advisory lock. It creates one saved index at a time, performs both VACUUMs, and
sets only maintenance_complete. Python subsequently verifies live Meili and
PostgreSQL counts before setting ready. No new daemon/service is installed.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import psycopg
from psycopg.types.json import Jsonb

from .core import canonical, sha
from .finalize import finalize, verify_complete
from .load import (
    CorpusBusy,
    CorpusLoader,
    MeiliClient,
    connect,
    parser,
    read_catalog,
    request_timeout,
)
from .release import GitHubStore, LocalStore, safe

ROOT = Path(__file__).resolve().parents[2]


class PortainerMaintenance:
    """Only the selected standalone stack's running postgres service may exec."""

    def __init__(
        self,
        origin,
        key,
        endpoint,
        stack_id,
        stack_name,
        *,
        access_id=None,
        access_secret=None,
        transport=None,
    ):
        parsed = urlsplit(origin)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "PORTAINER_URL must be an HTTPS origin without credentials"
            )
        if (
            not key
            or type(endpoint) is not int
            or endpoint < 1
            or type(stack_id) is not int
            or stack_id < 1
        ):
            raise ValueError(
                "Portainer API key and exact positive endpoint/stack IDs are required"
            )
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", stack_name):
            raise ValueError("invalid Portainer stack name")
        headers = {"X-API-Key": key}
        if bool(access_id) != bool(access_secret):
            raise ValueError("both Portainer Access service-token fields are required")
        if access_id:
            headers.update(
                {
                    "CF-Access-Client-Id": access_id,
                    "CF-Access-Client-Secret": access_secret,
                }
            )
        self.client = httpx.Client(
            base_url=origin.rstrip("/") + "/",
            headers=headers,
            timeout=60,
            follow_redirects=False,
            transport=transport,
        )
        self.endpoint, self.stack_id, self.stack_name = endpoint, stack_id, stack_name
        self.deadline = None

    @classmethod
    def from_env(cls):
        return cls(
            os.environ["PORTAINER_URL"],
            os.environ["PORTAINER_API_KEY"],
            int(os.environ["PORTAINER_ENDPOINT_ID"]),
            int(os.environ["PORTAINER_STACK_ID"]),
            os.environ["PORTAINER_STACK_NAME"],
            access_id=os.getenv("PORTAINER_CF_ACCESS_CLIENT_ID"),
            access_secret=os.getenv("PORTAINER_CF_ACCESS_CLIENT_SECRET"),
        )

    def close(self):
        self.client.close()

    def request(self, method, route, **kwargs):
        kwargs["timeout"] = request_timeout(self.deadline)
        response = self.client.request(method, route, **kwargs)
        if response.status_code >= 300:
            raise RuntimeError(
                f"Portainer {method} returned HTTP {response.status_code}"
            )
        return response.json() if response.content else {}

    def start(
        self, run_id, catalog_sha256, maintenance_memory_mb, database, sql_sha256
    ):
        safe(run_id)
        if not all(
            re.fullmatch(r"[0-9a-f]{64}", value)
            for value in (catalog_sha256, sql_sha256)
        ):
            raise ValueError("exact catalog and packaged SQL SHA-256 are required")
        if (
            type(maintenance_memory_mb) is not int
            or not 16 <= maintenance_memory_mb <= 512
        ):
            raise ValueError("maintenance memory must be 16..512 MiB")
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", database):
            raise ValueError("invalid PostgreSQL database name")
        stack = self.request("GET", f"api/stacks/{self.stack_id}")
        if (
            stack.get("Id"),
            stack.get("EndpointId"),
            stack.get("Name"),
            stack.get("Type"),
        ) != (self.stack_id, self.endpoint, self.stack_name, 2):
            raise ValueError(
                "selected Portainer standalone stack does not match configured identity"
            )
        prefix = f"api/endpoints/{self.endpoint}/docker"
        labels = {
            "com.docker.compose.project": self.stack_name,
            "com.docker.compose.service": "juddges-postgres",
        }
        containers = self.request(
            "GET",
            prefix + "/containers/json",
            params={
                "all": "false",
                "filters": json.dumps(
                    {"label": [f"{k}={v}" for k, v in labels.items()]}
                ),
            },
        )
        if not isinstance(containers, list) or len(containers) != 1:
            raise ValueError(
                "expected exactly one running postgres container for the selected stack"
            )
        container_id = containers[0].get("Id", "")
        if not re.fullmatch(r"[0-9a-f]{64}", container_id):
            raise ValueError("invalid container identity")
        container = self.request("GET", prefix + f"/containers/{container_id}/json")
        config = container.get("Config", {})
        if container.get("State", {}).get("Running") is not True or any(
            config.get("Labels", {}).get(k) != v for k, v in labels.items()
        ):
            raise ValueError(
                "selected container is not the running stack postgres service"
            )
        if not re.fullmatch(
            r"ghcr\.io/elconcept/juddges-postgres:[0-9a-f]{40}@sha256:[0-9a-f]{64}",
            config.get("Image", ""),
        ):
            raise ValueError(
                "postgres maintenance requires the verified digest-pinned deployment image"
            )
        result = self.request(
            "POST",
            prefix + f"/containers/{container_id}/exec",
            json={
                "User": "postgres",
                "Privileged": False,
                "AttachStdout": False,
                "AttachStderr": False,
                "Tty": False,
                "Cmd": [
                    "/bin/bash",
                    "/opt/juddges/corpus-indexes.sh",
                    run_id,
                    catalog_sha256,
                    str(maintenance_memory_mb),
                    database,
                    sql_sha256,
                ],
            },
        )
        exec_id = result.get("Id", "")
        if not re.fullmatch(r"[0-9a-f]{64}", exec_id):
            raise RuntimeError("Portainer did not return a valid maintenance exec ID")
        self.request(
            "POST",
            prefix + f"/exec/{exec_id}/start",
            json={"Detach": True, "Tty": False},
        )
        return exec_id

    def inspect(self, exec_id):
        if not re.fullmatch(r"[0-9a-f]{64}", exec_id):
            raise ValueError("invalid maintenance exec ID")
        return self.request(
            "GET", f"api/endpoints/{self.endpoint}/docker/exec/{exec_id}/json"
        )


def main(argv=None):
    argument_parser = parser()
    argument_parser.description = __doc__
    argument_parser.add_argument("--maintenance-memory-mb", type=int, default=256)
    args = argument_parser.parse_args(argv)
    if not 1 <= args.max_seconds <= 2700 or not 16 <= args.maintenance_memory_mb <= 512:
        raise ValueError(
            "poll seconds must be 1..2700 and maintenance memory 16..512 MiB"
        )
    store = LocalStore(args.local_store) if args.local_store else GitHubStore()
    with tempfile.TemporaryDirectory(prefix="juddges-catalog-") as directory:
        catalog = read_catalog(
            store, args.catalog_tag, args.catalog_sha256, Path(directory)
        )
    deadline = time.monotonic() + args.max_seconds
    exec_id = None
    with (
        connect() as conn,
        contextlib.closing(MeiliClient.from_env()) as meili,
        contextlib.closing(PortainerMaintenance.from_env()) as portainer,
    ):
        portainer.deadline = deadline
        while time.monotonic() < deadline:
            launch = False
            try:
                try:
                    with CorpusLoader(
                        conn, store, catalog, meili=meili, run_id=args.run_id
                    ) as loader:
                        run = loader.run()
                        if run["maintenance_complete"]:
                            status = finalize(
                                loader,
                                maintenance_memory_mb=args.maintenance_memory_mb,
                                max_seconds=args.max_seconds,
                                deadline=deadline,
                            )
                            print(
                                canonical({**loader.status(), "status": status}),
                                flush=True,
                            )
                            return 0
                        if exec_id is None:
                            # SQL repeats exact database counts under its own lock.
                            # Count scans and VACUUM may exceed a runner window.
                            verify_complete(
                                loader, database_counts=False, deadline=deadline
                            )
                            if (
                                run["expected_parts"]
                                and run["expected_parts"] != loader.expected_parts
                            ):
                                raise ValueError(
                                    "expected-part witness differs from verified catalog"
                                )
                            conn.execute(
                                "UPDATE juddges_corpus.runs SET expected_parts=%s WHERE run_id=%s",
                                (Jsonb(loader.expected_parts), loader.run_id),
                            )
                            run_id = loader.run_id
                            launch = True
                except CorpusBusy:
                    pass
                if launch:
                    exec_id = portainer.start(
                        run_id,
                        catalog.sha256,
                        args.maintenance_memory_mb,
                        os.environ["PGDATABASE"],
                        sha(ROOT / "deploy/synology/sql/corpus-indexes.sql"),
                    )
                    print(
                        canonical(
                            {
                                "status": "maintenance-started",
                                "run_id": run_id,
                                "exec_id": exec_id,
                            }
                        ),
                        flush=True,
                    )
                if exec_id is not None:
                    state = portainer.inspect(exec_id)
                    if state.get("Running") is not True:
                        if state.get("ExitCode") != 0:
                            raise RuntimeError(
                                "detached maintenance failed; inspect its private PGDATA/corpus-maintenance log and resume this catalog"
                            )
                        # A successful exit may also mean another process held
                        # the lock. Recheck the marker before relaunching.
                        exec_id = None
            except (TimeoutError, psycopg.errors.QueryCanceled, httpx.TimeoutException):
                # PostgreSQL statement_timeout uses whole milliseconds. Allow
                # that small rounding margin when identifying our deadline.
                if deadline - time.monotonic() > 0.05:
                    raise
                break
            print(
                canonical(
                    {"status": "maintenance-pending", "catalog_sha256": catalog.sha256}
                ),
                flush=True,
            )
            time.sleep(min(15, max(0, deadline - time.monotonic())))
    print(
        canonical(
            {
                "status": "checkpoint",
                "catalog_sha256": catalog.sha256,
                "message": "Polling deadline reached; repeat finalize. Any running detached maintenance continues.",
            }
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, psycopg.Error, httpx.HTTPError, OSError) as error:
        print(
            f"Corpus maintenance failed ({type(error).__name__}): {error}",
            file=sys.stderr,
        )
        raise SystemExit(1) from None
