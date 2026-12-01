#!/usr/bin/env python3
"""Verify the local census using only the evidence JSON/gzip and the Python standard library."""

import argparse
import gzip
import hashlib
import json
from decimal import Decimal
from pathlib import Path

COUNTERS = (
    "documents",
    "metadata_only_documents",
    "chunks",
    "text_bytes",
    "text_characters",
    "input_bytes",
    "input_characters",
    "nonspace_characters",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return sha(payload.encode("utf-8"))


def require(ok, label):
    if not ok:
        raise ValueError(label)


def add(rows, keys=COUNTERS):
    return {k: sum(row[k] for row in rows) for k in keys}


def source_digest(source, config_hash, keys):
    name = source["source_key"]
    units = []
    for i, u in enumerate(source["unit_digests"]):
        uid = f"{name}-{i:04d}"
        require(u["unit_id"] == uid, "unit order: " + uid)
        descriptor = {
            "tag": f"corpus-v1-{config_hash}-prepare-{name}",
            "name": uid + ".documents.parquet",
            "bytes": u["prepared_parquet_bytes"],
            "sha256": u["prepared_parquet_sha256"],
        }
        units.append(
            {
                "unit_id": uid,
                "config_hash": config_hash,
                **{k: u[k] for k in keys},
                "assets": {"documents": descriptor},
            }
        )
    return digest(
        {
            "schema_version": 1,
            "config_hash": config_hash,
            "source": name,
            "revision": source["revision"],
            "source_sha256": source["source_lfs_sha256"],
            "totals": add(units, keys),
            "units": units,
        }
    )


def verify(directory):
    report = json.loads((directory / "local-census-measurement.json").read_bytes())
    audit_bytes = (directory / "id-audit.json").read_bytes()
    source_bytes = (directory / "source-files.json").read_bytes()
    audit, source_list = json.loads(audit_bytes), json.loads(source_bytes)
    cfg = report["config"]
    new = digest(cfg)
    old = report["baseline_v1_config_hash"]
    require(
        new == report["config_hash"]
        and sha(audit_bytes) == cfg["id_audit_sha256"]
        and sha(source_bytes) == cfg["source_manifest_sha256"],
        "configuration or source manifest SHA-256",
    )
    archive = (directory / "local-census-source-observations.json.gz").read_bytes()
    require(
        sha(archive) == report["source_detail_sha256"],
        "source observations gzip SHA-256",
    )
    data = json.loads(gzip.decompress(archive))
    require(data["config_hash"] == new, "observation config")
    observed = data["source_measurements"]
    pointer_paths = [p["path"] for p in audit["raw_only_source_rows"]]
    expected = {
        Path(s["path"]).stem: s
        for s in source_list
        if s["dataset"] != "raw" or s["path"] in pointer_paths
    }
    index = {r["source_key"]: r for r in report["source_receipt_index"]}
    names = {r["source_key"] for r in observed}
    require(
        names == set(expected) == set(index)
        and len(names)
        == len(observed)
        == len(report["source_receipt_index"])
        == report["source_files_verified"]
        == 60,
        "source union",
    )
    units = []
    empty = []
    controls = []
    actual = []
    for r in observed:
        name = r["source_key"]
        s = expected[name]
        idx = index[name]
        t = r["totals"]
        b = r["unit_digests"]
        require(
            s["lfs_sha256"] == r["source_lfs_sha256"] == idx["source_lfs_sha256"]
            and s["revision"] == r["revision"]
            and s["path"] == r["path"]
            and s["size"] == r["source_bytes"],
            "pinned source: " + name,
        )
        selected = (
            pointer_paths.count(s["path"]) if s["dataset"] == "raw" else s["rows"]
        )
        require(
            t["documents"] == r["meili_checked_documents"] == selected
            and t == add(b)
            and len(b) == r["unit_count"] == idx["unit_count"],
            "source counters: " + name,
        )
        measured = r["source_measurement_profile"]
        require(measured in {old, new}, "unknown measured profile")
        measured_keys = (
            COUNTERS
            if measured == new
            else tuple(k for k in COUNTERS if k != "metadata_only_documents")
        )
        require(
            source_digest(r, measured, measured_keys)
            == r["validated_source_report_canonical_sha256"]
            == idx["actual_measured_source_report_canonical_sha256"],
            "measured source report: " + name,
        )
        require(
            source_digest(r, new, COUNTERS)
            == r["v2_equivalent_source_report_canonical_sha256"]
            == idx["v2_equivalent_source_report_canonical_sha256"],
            "v2 source report: " + name,
        )
        if measured == new:
            actual.append(name)
        else:
            require(t["metadata_only_documents"] == 0, "v1 cannot accept empty text")
        if control := r.get(
            "nonempty_control_actual_v1_source_report_canonical_sha256"
        ):
            require(
                source_digest(
                    r, old, tuple(k for k in COUNTERS if k != "metadata_only_documents")
                )
                == control,
                "paired control: " + name,
            )
            controls.append(name)
        require(
            len(r["exact_empty_rows"]) == t["metadata_only_documents"]
            and r["largest_serialized_meili_document_bytes"]
            <= report["meili_document_byte_limit"],
            "empty IDs or Meili cap: " + name,
        )
        empty.extend((name, i, sid) for i, sid in r["exact_empty_rows"])
        units.extend(b)
    require(
        sorted(controls) == sorted(report["healthy_v1_to_v2_digest_controls"])
        and controls
        and sorted(actual) == sorted(report["per_source_v2_actual_reruns"]),
        "v1/v2 coverage",
    )
    require(
        sorted(empty)
        == sorted(
            (x["source_key"], x["source_row"], x["source_id"])
            for x in report["empty_original_judgments"]
        ),
        "exact-empty ID inventory",
    )
    totals = add(units)
    require(
        totals == report["totals"]
        and totals["documents"] == audit["distinct_union"]
        and len(units) == report["unit_count"]
        and (len(units) + 199) // 200 == report["wave_count_at_200_units"],
        "union arithmetic",
    )
    rate = Decimal(report["online_usd_per_1000_characters"])
    reserved = sum(
        u["input_characters"] + (u["input_characters"] + 4) // 5 for u in units
    )
    require(
        reserved == report["reserved_billable_character_upper_bound"]
        and rate * reserved / 1000
        == Decimal(report["online_usd_upper_after_per_unit_20pct_reserves"]),
        "per-unit budget",
    )
    require(
        sum(u["prepared_parquet_bytes"] for u in units)
        == report["prepared_documents_parquet_bytes_discarded"]
        and totals["chunks"] * 1544
        == report["halfvec_768_payload_plus_pgvector_header_bytes"],
        "byte totals",
    )
    require(
        report["assets_published"] is False
        and report["can_authorize_paid_map"] is False,
        "measurement-only semantics",
    )
    return {
        "sources": len(observed),
        "units": len(units),
        **totals,
        "reserved_input_characters": reserved,
        "online_upper_usd": str(rate * reserved / 1000),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "evidence_directory",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    print(
        json.dumps(
            verify(parser.parse_args().evidence_directory), indent=2, ensure_ascii=False
        )
    )
