"""Deterministic synthetic enterprise benchmark corpus & labelled query generator (Phase 8)."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

_CATEGORIES = (
    ("hr", "HR Policy"),
    ("it", "IT Support Procedure"),
    ("security", "Security Standard"),
    ("ops", "Operations Runbook"),
    ("finance", "Finance & Expense Policy"),
    ("faq", "Internal FAQ"),
)

_TOPICS = {
    "hr": ("annual leave", "parental leave", "remote work stipend", "performance review", "onboarding checklist"),
    "it": ("VPN gateway", "SSO login", "laptop refresh", "DNS failover", "SSH bastion"),
    "security": ("MFA rotation", "JWT lifetime", "secret vaulting", "incident triage", "TLS minimum"),
    "ops": ("WAL archiving", "backup drill", "alert paging", "canary rollback", "SLO budget"),
    "finance": ("hotel cap", "per diem", "vendor invoice", "software procurement", "mileage rate"),
    "faq": ("badge replacement", "office hours", "guest wifi", "training budget", "holiday calendar"),
}


@dataclass(frozen=True)
class CorpusDocSpec:
    doc_key: str
    filename: str
    category: str
    tenant_id: str
    access_scope: str  # "tenant_wide" | "group:grp-sec"
    identifier: str
    fact_value: str
    topic: str
    checksum: str
    synthetic: bool = True


@dataclass(frozen=True)
class BenchmarkQuery:
    query_id: str
    query: str
    category: str  # "exact_id" | "semantic" | "paraphrase" | "multi_doc" | "unanswerable"
    tenant_id: str
    relevant_filenames: tuple[str, ...]
    answerable: bool = True


def generate_benchmark_corpus(
    out_dir: Path,
    *,
    num_docs: int = 50,
    seed: int = 42,
) -> tuple[list[CorpusDocSpec], list[BenchmarkQuery]]:
    """Generate a reproducible synthetic enterprise corpus (`num_docs` configurable)."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs: list[CorpusDocSpec] = []

    for i in range(num_docs):
        cat_key, cat_title = _CATEGORIES[i % len(_CATEGORIES)]
        topics = _TOPICS[cat_key]
        topic = topics[(i // len(_CATEGORIES)) % len(topics)]
        ident = f"{cat_key.upper()}-{100 + i}"
        val = f"{15 + (i * 7) % 85} units" if cat_key != "hr" else f"{18 + (i % 12)} days"
        if cat_key == "finance":
            val = f"{120 + (i * 15) % 240} EUR"
        if cat_key == "security":
            val = f"{30 + (i * 5) % 90} minutes"
        if cat_key == "ops":
            val = f"{5 + (i * 3) % 45} seconds"

        tenant = "bench-tenant-a"
        scope = "group:grp-sec" if (cat_key == "security" and i % 12 == 2) else "tenant_wide"
        filename = f"{i:03d}_{cat_key}_{ident.lower()}.txt"
        distractor_num = rng.randint(500, 999)

        text = (
            f"{cat_title}: {topic.title()} (SYNTHETIC BENCHMARK DOCUMENT)\n"
            f"Reference ID: {ident}\n"
            f"Revision: 2027.{1 + (i % 3)}\n\n"
            f"Section 1 — Policy Requirement\n"
            f"For {topic}, the authoritative enterprise threshold under {ident} is {val}. "
            f"Teams must verify compliance quarterly and record exceptions in the governance log.\n\n"
            f"Section 2 — Operational Context & Historical Note\n"
            f"Legacy guidance referenced ticket OLD-{distractor_num}, which is deprecated and must not be used "
            f"for active {cat_key} approvals. Contact the {cat_title} desk for escalations.\n"
        )
        fpath = out_dir / filename
        fpath.write_text(text, encoding="utf-8")
        checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
        specs.append(
            CorpusDocSpec(
                doc_key=ident,
                filename=filename,
                category=cat_key,
                tenant_id=tenant,
                access_scope=scope,
                identifier=ident,
                fact_value=val,
                topic=topic,
                checksum=checksum,
            )
        )

    # Build ~36 deterministic labelled queries across exact_id, semantic, paraphrase, multi_doc & unanswerable.
    queries: list[BenchmarkQuery] = []
    public_specs = [s for s in specs if s.access_scope == "tenant_wide"]
    sample_n = min(10, len(public_specs))
    for idx, s in enumerate(public_specs[:sample_n]):
        queries.append(
            BenchmarkQuery(
                query_id=f"q_exact_{idx:02d}",
                query=f"What is the threshold for {s.identifier}?",
                category="exact_id",
                tenant_id=s.tenant_id,
                relevant_filenames=(s.filename,),
            )
        )
    for idx, s in enumerate(public_specs[sample_n : sample_n * 2]):
        queries.append(
            BenchmarkQuery(
                query_id=f"q_sem_{idx:02d}",
                query=f"Enterprise {s.topic} policy value in {s.category} guidelines",
                category="semantic",
                tenant_id=s.tenant_id,
                relevant_filenames=(s.filename,),
            )
        )
    for idx, s in enumerate(public_specs[sample_n * 2 : min(sample_n * 3, len(public_specs))]):
        queries.append(
            BenchmarkQuery(
                query_id=f"q_para_{idx:02d}",
                query=f"How much is permitted under our current rules for {s.topic}?",
                category="paraphrase",
                tenant_id=s.tenant_id,
                relevant_filenames=(s.filename,),
            )
        )
    if len(public_specs) >= 6:
        for idx in range(3):
            a, b = public_specs[idx * 2], public_specs[idx * 2 + 1]
            queries.append(
                BenchmarkQuery(
                    query_id=f"q_multi_{idx:02d}",
                    query=f"Compare the thresholds for {a.identifier} and {b.identifier}.",
                    category="multi_doc",
                    tenant_id=a.tenant_id,
                    relevant_filenames=(a.filename, b.filename),
                )
            )
    for idx in range(3):
        queries.append(
            BenchmarkQuery(
                query_id=f"q_unans_{idx:02d}",
                query=f"What is the 2035 quantum teleportation travel allowance ZZZ-{idx}?",
                category="unanswerable",
                tenant_id="bench-tenant-a",
                relevant_filenames=(),
                answerable=False,
            )
        )

    manifest = {
        "synthetic": True,
        "seed": seed,
        "num_docs": num_docs,
        "num_queries": len(queries),
        "documents": [asdict(s) for s in specs],
        "queries": [asdict(q) for q in queries],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return specs, queries

