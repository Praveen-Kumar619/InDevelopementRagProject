"""Lightweight IR metrics (P@K, R@K, Hit@K, MRR, nDCG@K) and psutil resource snapshots."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import psutil


@dataclass(frozen=True)
class ResourceSnapshot:
    """Process-level and machine-level resource snapshot (clearly distinguished)."""

    process_rss_mb: float
    process_cpu_percent: float
    machine_total_ram_gb: float
    machine_available_ram_gb: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def capture_resource_snapshot() -> ResourceSnapshot:
    proc = psutil.Process()
    mem = proc.memory_info()
    vm = psutil.virtual_memory()
    return ResourceSnapshot(
        process_rss_mb=round(mem.rss / (1024 * 1024), 2),
        process_cpu_percent=round(proc.cpu_percent(interval=None), 2),
        machine_total_ram_gb=round(vm.total / (1024 ** 3), 2),
        machine_available_ram_gb=round(vm.available / (1024 ** 3), 2),
    )


def get_postgres_sizes(conn: Any, schema_name: str = "public") -> dict[str, Any]:
    """Measure PostgreSQL database size and `chunks` table/index bytes."""
    with conn.cursor() as cur:
        cur.execute("SELECT pg_database_size(current_database());")
        db_bytes = int(cur.fetchone()[0])
        cur.execute(
            """
            SELECT
                COALESCE(pg_relation_size(c.oid), 0),
                COALESCE(pg_indexes_size(c.oid), 0),
                COALESCE(pg_total_relation_size(c.oid), 0)
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = %s AND c.relname = 'chunks';
            """,
            (schema_name,),
        )
        row = cur.fetchone()
    rel_b, idx_b, tot_b = (int(row[0]), int(row[1]), int(row[2])) if row else (0, 0, 0)
    return {
        "database_size_mb": round(db_bytes / (1024 * 1024), 2),
        "chunks_table_mb": round(rel_b / (1024 * 1024), 2),
        "chunks_indexes_mb": round(idx_b / (1024 * 1024), 2),
        "chunks_total_mb": round(tot_b / (1024 * 1024), 2),
    }


def precision_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(retrieved_ids[:k])
    hits = sum(1 for doc in top if doc in relevant_ids)
    return hits / k


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    seen_hits = {doc for doc in retrieved_ids[:k] if doc in relevant_ids}
    return len(seen_hits) / len(relevant_ids)


def hit_rate_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    return 1.0 if any(doc in relevant_ids for doc in retrieved_ids[:k]) else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int | None = None) -> float:
    if not relevant_ids:
        return 0.0
    window = retrieved_ids[:k] if k is not None else retrieved_ids
    for rank, doc in enumerate(window, start=1):
        if doc in relevant_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids or k <= 0:
        return 0.0
    dcg = 0.0
    seen: set[str] = set()
    for rank, doc in enumerate(retrieved_ids[:k], start=1):
        if doc in relevant_ids and doc not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(doc)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(s[lo], 2)
    frac = idx - lo
    return round(s[lo] + (s[hi] - s[lo]) * frac, 2)

