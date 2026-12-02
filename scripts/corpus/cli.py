"""Run from repo root: python -m scripts.corpus.cli --help."""

import argparse
import asyncio
import datetime as dt
import json
import math
import os
import re
import tempfile
import time
from decimal import Decimal
from contextlib import ExitStack
from pathlib import Path

import httpx

from .budget import TARIFF, allowance, check_cutoff, gate
from .core import (
    COUNTERS,
    canonical,
    configuration,
    digest,
    release_tag,
    sources,
    totals,
    wave,
)
from .mapping import claim_history, map_unit, validate_unit
from .prepare import prepare
from .release import GitHubStore, LocalStore, json_file, read_json, verify
from .vertex import DRAIN_SECONDS, Predictor, adc


CPU_MODEL = "intfloat/multilingual-e5-base"


def is_cpu(cfg):
    return cfg.get("provider") == "onnxruntime" and cfg.get("model") == CPU_MODEL


def census(expected, reports, cfg):
    by_key = {r["source"]: r for r in reports}
    if set(by_key) != {s["key"] for s in expected} or len(by_key) != len(reports):
        raise ValueError("missing, unexpected or repeated source report")
    units = []
    for s in expected:
        r = by_key[s["key"]]
        if (
            r["source_sha256"] != s["lfs_sha256"]
            or r["revision"] != s["revision"]
            or r["config_hash"] != digest(cfg)
            or totals(r["units"]) != r["totals"]
            or r["totals"]["documents"] != s["selected_rows"]
        ):
            raise ValueError("inconsistent source report: " + s["key"])
        for i, u in enumerate(r["units"]):
            uid = f"{s['key']}-{i:04d}"
            a = u["assets"]["documents"]
            if (
                u["unit_id"] != uid
                or u["config_hash"] != digest(cfg)
                or a["tag"] != release_tag("prepare", cfg, s["key"])
                or a["name"] != f"{uid}.documents.parquet"
                or any(type(u[k]) is not int or u[k] < 0 for k in COUNTERS)
                or u["documents"] < 1
                or not 0 <= u["metadata_only_documents"] <= u["documents"]
                or (u["chunks"] == 0)
                != (u["metadata_only_documents"] == u["documents"])
                or (u["input_characters"] == 0) != (u["chunks"] == 0)
            ):
                raise ValueError("invalid census unit " + uid)
        units.extend(r["units"])
    counts = totals(units)
    if is_cpu(cfg):
        pricing = {
            "online_usd_all_characters": "0",
            "online_usd_including_retries": "0",
            "cost_basis": "local CPU; no external embedding API charge",
        }
    else:
        rate = TARIFF[cfg["model"]]
        pricing = {
            "online_usd_all_characters": str(rate * counts["input_characters"] / 1000),
            "online_usd_including_retries": str(
                rate * sum(allowance(u["input_characters"]) for u in units) / 1000
            ),
        }
    return {
        "schema_version": 1,
        "config_hash": digest(cfg),
        "config": cfg,
        "units": units,
        "totals": counts,
        "wave_count": (len(units) + 199) // 200,
        **pricing,
    }


def pilot_units(all_units):
    groups = ("court-", "nsa-", "raw_")
    return [
        next(u for u in all_units if u["unit_id"].startswith(prefix))
        for prefix in groups
    ]


def read_sealed(store, tag, name, out):
    if not store.sealed(tag):
        raise ValueError("missing immutable release " + tag)
    return read_json(store, tag, name, out)


def publish(store, tag, name, data, out):
    descriptor = store.put(tag, json_file(out, name, data))
    store.seal(tag)
    return descriptor


def prepare_one(store, cfg, source, out, file=None):
    tag = release_tag("prepare", cfg, source["key"])
    if "source.json" in store.assets(tag):
        result = read_json(store, tag, "source.json", out)
        census([source], [result], cfg)
        for unit in result["units"]:
            verify(store, unit["assets"]["documents"])
        store.seal(tag)
        return result
    if file is None:
        from huggingface_hub import hf_hub_download

        file = hf_hub_download(
            repo_id=source["dataset_id"],
            repo_type="dataset",
            filename=source["path"],
            revision=source["revision"],
        )
    result = prepare(file, source, cfg, out)
    for unit in result["units"]:
        store.put(tag, out / unit["assets"]["documents"]["name"])
    publish(store, tag, "source.json", result, out)
    return result


def checked_catalog(scope, finished, cfg):
    by_id = {u["unit_id"]: u for u in finished}
    if len(by_id) != len(finished) or set(by_id) != {u["unit_id"] for u in scope}:
        raise ValueError("incomplete or duplicated Map results")
    ordered = [by_id[u["unit_id"]] for u in scope]
    for input_unit, result in zip(scope, ordered, strict=True):
        validate_unit(input_unit, result)
        if result["config"] != cfg:
            raise ValueError("Map profile mismatch")
    return dict(
        schema_version=1,
        config_hash=digest(cfg),
        config=cfg,
        units=ordered,
        **totals(ordered),
    )


def require_pilot(store, cfg, all_units, out):
    pilot = read_sealed(store, release_tag("pilot", cfg), "catalog.json", out)
    if checked_catalog(pilot_units(all_units), pilot["units"], cfg) != pilot:
        raise ValueError("pilot catalog validation failed")
    evidence = json.loads(os.environ.get("CORPUS_PILOT_EVIDENCE") or "{}")
    descriptor = store.assets(release_tag("pilot", cfg))["catalog.json"]
    verify_pilot_evidence(evidence, descriptor["sha256"])
    return slice_size(pilot["units"], evidence, max(u["chunks"] for u in all_units))


def slice_size(pilot, evidence, largest_unit):
    minutes = evidence.get("target_minutes")
    cap = evidence.get("max_chunks_per_job")
    if (
        type(minutes) is not int
        or not 20 <= minutes <= 35
        or type(cap) is not int
        or cap < 1
    ):
        raise ValueError(
            "pilot sizing decision requires target_minutes (20–35) and max_chunks_per_job"
        )
    times = [
        max(u["elapsed_seconds"], u["calibration"]["prediction_seconds"]) / u["chunks"]
        for u in pilot
        if u["chunks"]
    ]
    if not times or not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError("invalid measured pilot throughput")
    if (
        min(cap, largest_unit) * max(times) > minutes * 60
        or math.ceil(largest_unit / cap) > 380
    ):
        raise ValueError(
            "slice exceeds measured time target or per-release checkpoint capacity"
        )
    return cap


def settled_units(store, cfg, units, evidence, out):
    proofs = evidence.get("settled_catalogs", {})
    if not isinstance(proofs, dict):
        raise TypeError(
            "settled_catalogs must map pilot/wave catalog names to exact asset hashes"
        )
    if not proofs:
        return set()
    tag = release_tag("settlement", cfg, digest(proofs))
    if store.sealed(tag):
        return set(read_json(store, tag, "units.json", out))
    completed = set()
    for name, sha in proofs.items():
        if name == "pilot":
            scope = pilot_units(units)
        elif re.fullmatch(r"wave-[0-9]{4}", name):
            scope = wave(units, int(name[5:]))
        else:
            raise ValueError("settlement must reference a published pilot/wave")
        release = release_tag(name, cfg)
        data = read_sealed(store, release, "catalog.json", out)
        if store.assets(release)["catalog.json"][
            "sha256"
        ] != sha or data != checked_catalog(scope, data["units"], cfg):
            raise ValueError("settled catalog mismatch")
        completed.update(u["unit_id"] for u in scope)
    publish(store, tag, "units.json", sorted(completed), out)
    return completed


def bind_limits(store, cfg, evidence, out):
    tag = release_tag("allocation-limits", cfg)
    limits = {
        k: str(Decimal(str(evidence[k])).normalize())
        for k in ("embedding_budget_usd", "online_usd_per_1000_characters")
    }
    if "limits.json" in store.assets(tag):
        initial = read_json(store, tag, "limits.json", out)
        if Decimal(limits["embedding_budget_usd"]) > Decimal(
            initial["embedding_budget_usd"]
        ) or Decimal(limits["online_usd_per_1000_characters"]) != Decimal(
            initial["online_usd_per_1000_characters"]
        ):
            raise ValueError("lifetime corpus allocation or verified price changed")
        store.seal(tag)
    else:
        publish(store, tag, "limits.json", limits, out)


def verify_pilot_evidence(evidence, sha256):
    if (
        evidence.get("ui_smoke_passed") is not True
        or evidence.get("pilot_sha256") != sha256
        or not evidence.get("evidence_ref")
    ):
        raise ValueError(
            "verified UI smoke evidence matching published pilot catalog required"
        )


def verify_cpu_pilot_evidence(evidence, sha256, cfg):
    """Validate an operator's actual UI/RAG receipt, never manufacture one."""
    if not isinstance(evidence, dict):
        raise ValueError("CPU UI/RAG evidence must be an object")
    verify_pilot_evidence(evidence, sha256)
    query = evidence.get("query_encoder")
    if (
        evidence.get("schema_version") != 1
        or evidence.get("config_hash") != digest(cfg)
        or any(evidence.get(key) is not True for key in (
            "rag_smoke_passed", "polish_retrieval_passed", "rag_citations_verified"
        ))
        or not isinstance(evidence.get("evidence_ref"), str)
        or not evidence["evidence_ref"].strip()
        or not isinstance(query, dict)
        or query.get("execution") != "remote"
        or query.get("profile_hash") != digest(cfg)
        or query.get("model_sha256") != cfg["model_sha256"]
        or query.get("tokenizer_sha256") != cfg["tokenizer_sha256"]
        or not isinstance(query.get("evidence_ref"), str)
        or not query["evidence_ref"].strip()
    ):
        raise ValueError("CPU full Map requires actual UI/RAG evidence and matching remote query profile")
    try:
        verified = dt.datetime.fromisoformat(evidence["verified_at_utc"].replace("Z", "+00:00"))
    except (KeyError, AttributeError, TypeError, ValueError) as ex:
        raise ValueError("CPU UI/RAG receipt requires a UTC verification timestamp") from ex
    if verified.utcoffset() != dt.timedelta(0):
        raise ValueError("CPU UI/RAG receipt requires a UTC verification timestamp")


def require_cpu_pilot(store, cfg, all_units, out):
    tag = release_tag("pilot", cfg)
    pilot = read_sealed(store, tag, "catalog.json", out)
    if checked_catalog(pilot_units(all_units), pilot["units"], cfg) != pilot:
        raise ValueError("CPU pilot catalog validation failed")
    measured = []
    for unit in pilot["units"]:
        if not unit["chunks"]:
            continue
        stats = unit.get("calibration", {})
        seconds = stats.get("prediction_seconds")
        if (
            stats.get("execution") != "cpu-local"
            or stats.get("requests") != unit["chunks"]
            or stats.get("retries") != 0
            or type(seconds) not in (int, float)
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError("CPU pilot requires actual batch-1 throughput receipts")
        measured.append(seconds)
    if not measured:
        raise ValueError("CPU pilot contains no measured text chunks")
    evidence = json.loads(os.environ.get("CORPUS_CPU_PILOT_EVIDENCE") or "{}")
    verify_cpu_pilot_evidence(evidence, store.assets(tag)["catalog.json"]["sha256"], cfg)


def cpu_plan(store, cfg, args, out):
    if not is_cpu(cfg):
        raise ValueError("CPU planning requires the explicit E5 profile")
    report = read_sealed(store, release_tag("census", cfg), "census.json", out)
    if (
        report["config"] != cfg
        or report["config_hash"] != digest(cfg)
        or report["totals"]["documents"] != 2691850
    ):
        raise ValueError("complete pinned CPU census is required")
    units = report["units"]
    if args.scope == "pilot":
        return pilot_units(units)
    require_cpu_pilot(store, cfg, units, out)
    return wave(units, args.wave)


def cpu_worker_units(units, worker_index, workers=20):
    if (
        type(workers) is not int or not 1 <= workers <= 20
        or type(worker_index) is not int or not 0 <= worker_index < workers
    ):
        raise ValueError("CPU worker index/count outside permitted range")
    return units[worker_index::workers]


def cpu_assets(cfg, *, tokenizer_only):
    from .cpu_e5 import download_assets

    directory = Path(os.environ.setdefault(
        "CORPUS_CPU_MODEL_DIR",
        str(Path(os.getenv("RUNNER_TEMP", tempfile.gettempdir())) / "juddges-cpu-model" / cfg["profile"]),
    ))
    download_assets(cfg, directory, tokenizer_only=tokenizer_only)
    return directory


def run_cpu_worker(store, cfg, args, out):
    from .cpu_mapping import map_cpu_unit, partial_receipt

    selected = cpu_worker_units(cpu_plan(store, cfg, args, out), args.worker_index, args.workers)
    deadline = os.getenv("CORPUS_MAP_DEADLINE")
    admit_until = time.monotonic() + int(deadline) - time.time() - 120 if deadline else None
    pool, paused, complete = None, False, 0
    with ExitStack() as stack:
        for unit in selected:
            tag = release_tag("map", cfg, unit["unit_id"])
            handoff = args.handoff_dir / digest(cfg) / unit["unit_id"]
            finished = "manifest.json" in store.assets(tag)
            if not finished and (paused or (admit_until is not None and time.monotonic() >= admit_until)):
                result = partial_receipt(unit, requires_handoff=(handoff / "pending.json").exists())
            else:
                if not finished and unit["chunks"] and pool is None:
                    from .cpu_e5 import CpuPool

                    cpus = sorted(os.sched_getaffinity(0))
                    if len(cpus) < 4:
                        raise ValueError("CPU worker requires four allowed logical CPUs")
                    directory = cpu_assets(cfg, tokenizer_only=False)
                    # The actual hosted AVX2 pilot favored one four-CPU process.
                    # One model copy also uses less memory than two 2-CPU copies.
                    pool = stack.enter_context(CpuPool(cfg, directory, (tuple(cpus[:4]),)))
                with tempfile.TemporaryDirectory(dir=out) as directory:
                    result = map_cpu_unit(
                        store, cfg, unit, Path(directory), pool,
                        handoff=handoff,
                        admit_until=admit_until,
                    )
            json_file(args.receipts, unit["unit_id"] + ".json", result)
            paused |= result.get("status") == "partial"
            complete += result.get("status") != "partial"
    return {
        "status": "partial" if paused else "complete",
        "worker_index": args.worker_index,
        "assigned_units": len(selected),
        "completed_units": complete,
        "rerun_wave": args.wave if paused else None,
    }


def bind_project(store, cfg, project, location, out):
    # One paid allocation across dispatches, models, projects and branches. A different
    # embedding space gets separate artifacts, but cannot silently reuse this $270 grant.
    tag = "corpus-v1-vertex-allocation"
    evidence = {"config_hash": digest(cfg), "project": project, "location": location}
    if "allocation.json" in store.assets(tag):
        if read_json(store, tag, "allocation.json", out) != evidence:
            raise ValueError(
                "this corpus allocation already belongs to another project, region or model"
            )
        store.seal(tag)
    else:
        publish(store, tag, "allocation.json", evidence, out)


def plan(store, cfg, args, out):
    report = read_sealed(store, release_tag("census", cfg), "census.json", out)
    if (
        report["config"] != cfg
        or report["config_hash"] != digest(cfg)
        or report["totals"]["documents"] != 2691850
    ):
        raise ValueError("complete pinned census is required")
    all_units = report["units"]
    scope = pilot_units(all_units) if args.scope == "pilot" else all_units
    limit = require_pilot(store, cfg, all_units, out) if args.scope == "full" else None
    evidence = json.loads(os.environ.get("CORPUS_BUDGET_EVIDENCE") or "{}")
    project, location = os.environ.get("GCP_PROJECT_ID"), os.environ.get("GCP_LOCATION")
    upper = gate(
        cfg,
        scope,
        evidence,
        project,
        location,
        settled=settled_units(store, cfg, all_units, evidence, out),
    )
    bind_limits(store, cfg, evidence, out)
    evidence = dict(evidence, slice_chunks=limit)
    return scope if args.scope == "pilot" else wave(scope, args.wave), evidence, upper


async def vectorize(store, cfg, unit, evidence, out, handoff):
    # ADC material is loaded lazily. Finished units return after checksum verification.
    if isinstance(store, LocalStore):
        raise TypeError("live predictions require GitHub storage")
    token = None

    def access_token():
        nonlocal token
        if token is None:
            token = adc()
        return token()

    deadline = os.getenv("CORPUS_MAP_DEADLINE")
    admit_until = (
        time.monotonic() + int(deadline) - time.time() - DRAIN_SECONDS
        if deadline
        else None
    )
    async with httpx.AsyncClient(timeout=httpx.Timeout(70.0, connect=10.0)) as client:
        predictor = Predictor(
            cfg,
            evidence["project"],
            evidence["location"],
            evidence["rpm"] / 20,
            evidence["tpm"] / 20,
            client,
            access_token,
            admit_until=admit_until,
            authorize=lambda: check_cutoff(cfg["model"], evidence["expires_on"]),
        )
        result = await map_unit(
            store,
            cfg,
            unit,
            out,
            predictor.predict,
            slice_chunks=evidence["slice_chunks"],
            handoff=handoff,
            admit_until=admit_until,
        )
    return result


def repair_upload(store, cfg, tag, name, asset_id, out, *, unit=None):
    prefix = "corpus-v1-" + digest(cfg) + "-"
    if is_cpu(cfg) and (not tag.startswith(prefix) or name.startswith(("claim-", "reconciled-", "continue-"))):
        raise ValueError("CPU repair requires its own non-financial draft payload")
    if not tag.startswith(prefix) and tag != "corpus-v1-vertex-allocation":
        raise ValueError("repair requires a managed corpus draft")
    existing = store.assets(tag)
    if store.starters.get(tag, {}).get(name) != asset_id:
        raise ValueError("exact starter asset ID is required")
    if name.startswith("claim-"):
        if (
            not unit
            or tag != release_tag("map", cfg, unit["unit_id"])
            or not re.fullmatch(r"claim-\d{4}\.json", name)
        ):
            raise ValueError("cannot reconcile claim without its immutable census unit")
        marker = "reconciled-" + name
        if marker in existing:
            if read_json(store, tag, marker, out)["starter_asset_id"] != asset_id:
                raise ValueError("conflicting starter asset ID on reconciliation")
        else:
            slot, used = claim_history(store, tag, out)
            if name != f"claim-{slot:04d}.json":
                raise ValueError("ambiguous claim is not the next durable slot")
            width = cfg["checkpoint_chunks"]
            # At most one checkpoint can be reserved by this slot. Include 5% retries,
            # cap at the unused unit envelope, and keep this debit forever.
            primary = min(unit["input_characters"], width * cfg["window_bytes"])
            cap = allowance(unit["input_characters"])
            if not 0 <= used <= cap:
                raise ValueError("invalid prior claim total")
            total = min(cap, used + primary + (primary + 19) // 20)
            store.put(
                tag,
                json_file(
                    out,
                    marker,
                    {
                        "characters": total - used,
                        "total": total,
                        "starter_asset_id": asset_id,
                        "input_unit_hash": digest(unit),
                    },
                ),
                exclusive=True,
            )
    store.remove_starter(tag, name, asset_id)
    return {"tag": tag, "reconciled_asset": name, "starter_asset_id": asset_id}


def run(args, out):
    cfg = configuration(args.model)
    entries = sources()
    if args.command == "config":
        return {"config_hash": digest(cfg), "config": cfg}
    if args.command == "tags":
        return {kind: release_tag(kind, cfg) for kind in ("census", "pilot", "catalog")}
    if args.command == "sources":
        return [s["key"] for s in entries]
    if args.local_store and not is_cpu(cfg) and args.command in ("plan-map", "map", "repair-upload"):
        raise ValueError("paid Map requires a durable GitHub allocation")
    store = LocalStore(args.local_store) if args.local_store else GitHubStore()
    if args.command == "repair-upload":
        unit = None
        if args.asset.startswith("claim-"):
            report = read_sealed(store, release_tag("census", cfg), "census.json", out)
            unit = next(
                (
                    u
                    for u in report["units"]
                    if release_tag("map", cfg, u["unit_id"]) == args.tag
                ),
                None,
            )
        return repair_upload(
            store, cfg, args.tag, args.asset, args.asset_id, out, unit=unit
        )
    if args.command == "prepare":
        src = next((s for s in entries if s["key"] == args.source), None)
        if not src:
            raise ValueError("unknown pinned source")
        if is_cpu(cfg) and "source.json" not in store.assets(release_tag("prepare", cfg, src["key"])):
            cpu_assets(cfg, tokenizer_only=True)
        report = prepare_one(store, cfg, src, out, args.file)
        return report["totals"]
    if args.command == "prepare-local":
        if not args.local_store:
            raise ValueError("synthetic inputs require --local-store")
        source = json.loads(args.source_spec.read_text())
        source["selection"] = {int(k): v for k, v in source["selection"].items()}
        return prepare_one(store, cfg, source, out, args.file)["totals"]
    if args.command == "census":
        reports = [
            read_sealed(
                store, release_tag("prepare", cfg, s["key"]), "source.json", out
            )
            for s in entries
        ]
        data = census(entries, reports, cfg)
        descriptor = publish(
            store, release_tag("census", cfg), "census.json", data, out
        )
        return {
            "asset": descriptor,
            "totals": data["totals"],
            "wave_count": data["wave_count"],
            "online_usd_including_retries": data["online_usd_including_retries"],
        }
    if is_cpu(cfg) and args.command in ("plan-map", "map", "map-cpu-worker"):
        if args.command == "plan-map":
            return [u["unit_id"] for u in cpu_plan(store, cfg, args, out)]
        if args.command == "map":
            raise ValueError("use map-cpu-worker for CPU inference")
        return run_cpu_worker(store, cfg, args, out)
    if args.command == "map-cpu-worker":
        raise ValueError("map-cpu-worker requires the explicit E5 profile")
    if args.command in ("plan-map", "map"):
        selected, evidence, upper = plan(store, cfg, args, out)
        if args.command == "plan-map":
            bind_project(store, cfg, evidence["project"], evidence["location"], out)
            return [u["unit_id"] for u in selected]
        unit = next((u for u in selected if u["unit_id"] == args.unit), None)
        if not unit:
            raise ValueError("unit outside approved scope/wave")
        bind_project(store, cfg, evidence["project"], evidence["location"], out)
        result = asyncio.run(
            vectorize(
                store,
                cfg,
                unit,
                evidence,
                out,
                args.handoff_dir / digest(cfg) / unit["unit_id"],
            )
        )
        if args.receipts:
            json_file(args.receipts, unit["unit_id"] + ".json", result)
        if result.get("status") == "partial":
            return result
        return {
            "unit_id": unit["unit_id"],
            "scope_cost_upper_usd": str(upper),
            "chunks": result["chunks"],
            "token_count": result["token_count"],
            "calibration": result["calibration"],
            "elapsed_seconds": result["elapsed_seconds"],
        }
    report = read_sealed(store, release_tag("census", cfg), "census.json", out)
    units = report["units"]
    if is_cpu(cfg) and (
        args.command == "catalog"
        or (args.command == "finish-wave" and args.scope == "full")
    ):
        require_cpu_pilot(store, cfg, units, out)
    if args.command == "finish-wave":
        subset = pilot_units(units) if args.scope == "pilot" else wave(units, args.wave)
        finished = [
            json.loads(path.read_text()) for path in args.receipts.glob("*.json")
        ]
        if len(finished) != len(subset) or {x["unit_id"] for x in finished} != {
            x["unit_id"] for x in subset
        }:
            raise ValueError("missing, duplicated or unrelated Map receipts")
        pending = [r["unit_id"] for r in finished if r.get("status") == "partial"]
        if pending:
            return {
                "status": "partial",
                "rerun_wave": args.wave,
                "unfinished_units": pending,
                "handoff_units": [
                    r["unit_id"] for r in finished if r.get("requires_handoff")
                ],
            }
        data = checked_catalog(subset, finished, cfg)
        # A receipt artifact is just a transport. Anchor each one to its published manifest.
        for result in data["units"]:
            tag = release_tag("map", cfg, result["unit_id"])
            store.verify_receipt(tag, result, out)
        kind = "pilot" if args.scope == "pilot" else f"wave-{args.wave:04d}"
        return publish(store, release_tag(kind, cfg), "catalog.json", data, out)
    if args.command == "catalog":
        finished = []
        for i in range(report["wave_count"]):
            data = read_sealed(
                store, release_tag(f"wave-{i:04d}", cfg), "catalog.json", out
            )
            if data != checked_catalog(wave(units, i), data["units"], cfg):
                raise ValueError("inconsistent wave index")
            finished.extend(data["units"])
        return publish(
            store,
            release_tag("catalog", cfg),
            "catalog.json",
            checked_catalog(units, finished, cfg),
            out,
        )
    raise ValueError("unknown command")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=["text-multilingual-embedding-002", "gemini-embedding-001", CPU_MODEL],
        default="text-multilingual-embedding-002",
    )
    parser.add_argument(
        "--local-store", type=Path, help="offline, write-once release directory"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("config", "tags", "sources", "census", "catalog"):
        sub.add_parser(name)
    p = sub.add_parser("repair-upload")
    p.add_argument("--tag", required=True)
    p.add_argument("--asset", required=True)
    p.add_argument("--asset-id", type=int, required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source", required=True)
    p.add_argument("--file", type=Path)
    p = sub.add_parser("prepare-local")
    p.add_argument("--source-spec", required=True, type=Path)
    p.add_argument("--file", required=True, type=Path)
    for name in ("plan-map", "map", "map-cpu-worker", "finish-wave"):
        p = sub.add_parser(name)
        p.add_argument("--scope", choices=["pilot", "full"], required=True)
        p.add_argument("--wave", type=int, default=0)
        if name in ("map", "map-cpu-worker"):
            p.add_argument("--handoff-dir", type=Path, default=Path("corpus-handoff"))
        if name == "map":
            p.add_argument("--unit", required=True)
        if name == "map-cpu-worker":
            p.add_argument("--worker-index", type=int, required=True)
            p.add_argument("--workers", type=int, default=20)
        if name in ("map", "map-cpu-worker", "finish-wave"):
            p.add_argument("--receipts", type=Path, required=name != "map")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(canonical(run(args, Path(tmp))))


if __name__ == "__main__":
    main()
