"""A fixed per-unit spending envelope survives network errors and runner restarts."""

import datetime as dt
from decimal import Decimal, InvalidOperation

from .core import digest

TARIFF = {
    "text-multilingual-embedding-002": Decimal("0.000025"),
    "gemini-embedding-001": Decimal("0.00015"),
}


def allowance(characters):
    return (
        characters + (characters + 4) // 5
    )  # 20% covers retries and ambiguous segments.


def check_cutoff(model, expires_on, today=None):
    today = today or dt.datetime.now(dt.UTC).date()
    if dt.date.fromisoformat(expires_on) <= today:
        raise ValueError("credit verification expired")
    if model == "text-multilingual-embedding-002" and today >= dt.date(2027, 4, 1):
        raise ValueError("legacy model retired")


def gate(cfg, units, evidence, project, location, today=None, *, settled=frozenset()):
    today = today or dt.datetime.now(dt.UTC).date()
    if (
        not evidence
        or evidence.get("budget_verified") is not True
        or evidence.get("sku_verified") is not True
    ):
        raise ValueError("verified eligible credit and regional SKU evidence required")
    if (
        not project
        or not location
        or evidence.get("project") != project
        or evidence.get("location") != location
        or evidence.get("config_hash") != digest(cfg)
        or evidence.get("model") != cfg["model"]
        or not evidence.get("evidence_ref")
    ):
        raise ValueError("invalid, expired, or mismatched credit evidence")
    check_cutoff(cfg["model"], evidence["expires_on"], today)
    for key in ("rpm", "tpm"):
        if type(evidence.get(key)) is not int or evidence[key] <= 0:
            raise ValueError(f"verified positive project-wide {key} required")
    try:
        credit = Decimal(str(evidence["eligible_credit_usd"]))
        budget = Decimal(str(evidence["embedding_budget_usd"]))
        rate = Decimal(str(evidence["online_usd_per_1000_characters"]))
    except (KeyError, InvalidOperation) as ex:
        raise ValueError("invalid USD limit") from ex
    if (
        not all(x.is_finite() and x > 0 for x in (budget, credit, rate))
        or budget > 270
        or rate < TARIFF[cfg["model"]]
    ):
        raise ValueError("invalid online tariff, credit or embedding ceiling")
    if not units or any(
        type(u["input_characters"]) is not int
        or u["input_characters"] < 0
        or (
            u["input_characters"] == 0
            and (
                u.get("chunks") != 0
                or not u.get("documents")
                or u["documents"] != u.get("metadata_only_documents")
            )
        )
        for u in units
    ):
        raise ValueError("invalid census unit")
    upper = rate * sum(allowance(u["input_characters"]) for u in units) / 1000
    outstanding = (
        rate
        * sum(
            allowance(u["input_characters"])
            for u in units
            if u.get("unit_id") not in settled
        )
        / 1000
    )
    if outstanding > max(Decimal(0), credit - Decimal(30)):
        raise ValueError(
            f"outstanding upper bound ${outstanding} exceeds verified credit after reserve"
        )
    if upper > budget:
        raise ValueError(
            f"whole-scope cost upper bound ${upper} exceeds verified funds"
        )
    return upper
