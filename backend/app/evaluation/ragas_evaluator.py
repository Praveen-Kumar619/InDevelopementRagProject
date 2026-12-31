"""Genuine local-first 4-metric RAGAS integration (ragas==0.4.4) with metric-specific applicability."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from langchain_core.embeddings import Embeddings

from app.embeddings.embedder import LocalEmbedder
from app.evaluation.config import SUPPORTED_RAGAS_METRICS
from app.evaluation.records import EvaluationRecord
from app.generation.langchain_ollama import LocalOllamaChatModel

GENERATION_RAGAS_METRICS = frozenset({"faithfulness", "answer_relevancy"})
RETRIEVAL_RAGAS_METRICS = frozenset({"context_precision", "context_recall"})

_METRIC_COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "faithfulness": ("faithfulness",),
    "answer_relevancy": ("answer_relevancy",),
    "context_precision": (
        "llm_context_precision_with_reference",
        "context_precision",
    ),
    "context_recall": ("context_recall", "llm_context_recall"),
}


class LocalSentenceTransformerEmbeddings(Embeddings):
    """LangChain Embeddings adapter backed by our verified offline `LocalEmbedder`."""

    def __init__(self, embedder: LocalEmbedder) -> None:
        self.embedder = embedder

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        for t in texts:
            clean = t.strip() if isinstance(t, str) and t.strip() else " "
            vec = self.embedder.embed_text(clean)
            out.append([float(x) for x in vec])
        return out

    def embed_query(self, text: str) -> list[float]:
        clean = text.strip() if isinstance(text, str) and text.strip() else " "
        vec = self.embedder.embed_query(clean)
        return [float(x) for x in vec]


def to_ragas_sample(
    record: EvaluationRecord,
    *,
    use_generation_context: bool = True,
) -> Any:
    """Convert an `EvaluationRecord` to a genuine `ragas.SingleTurnSample`."""
    from ragas import SingleTurnSample

    contexts = (
        list(record.generation_contexts)
        if use_generation_context
        else list(record.retrieved_contexts)
    )
    return SingleTurnSample(
        user_input=record.question,
        retrieved_contexts=contexts,
        response=record.answer or "",
        reference=record.reference_answer or "",
    )


def _clean_score(val: Any) -> tuple[float | None, str | None]:
    """Validate numeric score while strictly preserving valid `0.0` values."""
    if val is None or isinstance(val, bool):
        return None, "missing_score"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None, f"non_numeric_score:{val!r}"
    if not math.isfinite(f):
        return None, "non_finite_score"
    return round(f, 4), None


def _extract_metric_value(df: Any, metric_name: str) -> Any:
    aliases = _METRIC_COLUMN_ALIASES.get(metric_name, (metric_name,))
    for col in aliases:
        if col in df.columns:
            return df.iloc[0][col]
    for col in df.columns:
        if metric_name in str(col).lower():
            return df.iloc[0][col]
    return None


def classify_metric_applicability(
    record: EvaluationRecord,
    metric_name: str,
) -> tuple[bool, str]:
    """Determine metric-specific applicability (decoupling retrieval from generation abstention).

    Rules:
    - `faithfulness`, `answer_relevancy`: require answerable, non-abstained substantive answer
      and explicitly provided non-empty `generation_contexts`.
    - `context_precision`, `context_recall`: apply to ALL answerable questions with reference
      answers — even when generation abstained!
    - Unsupported questions are evaluated via deterministic abstention metrics (inapplicable here).
    """
    if metric_name not in SUPPORTED_RAGAS_METRICS:
        return False, f"unsupported_metric:{metric_name}"

    if not record.answerable:
        return False, "inapplicable_unsupported_question"

    if metric_name in GENERATION_RAGAS_METRICS:
        if record.abstained or not (record.answer or "").strip():
            return False, "inapplicable_abstained_or_empty_answer"
        if not record.generation_context_provided:
            return False, "inapplicable_missing_generation_context_metadata"
        if not record.generation_contexts:
            return False, "inapplicable_empty_generation_context"
        return True, "applicable"

    # Retrieval metrics: evaluate answerable questions even if generator abstained!
    if not (record.reference_answer or "").strip():
        return False, "inapplicable_missing_reference_answer"
    if not record.retrieved_contexts:
        return False, "inapplicable_empty_retrieved_contexts"
    return True, "applicable"


def evaluate_record_with_ragas(
    rec: EvaluationRecord,
    *,
    chat_model: LocalOllamaChatModel,
    embedder: LocalEmbedder,
    metrics: Sequence[str] = SUPPORTED_RAGAS_METRICS,
    skip_completed: bool = False,
    retry_failed: bool = True,
    on_metric_complete: Callable[[EvaluationRecord, str], None] | None = None,
) -> EvaluationRecord:
    """Evaluate one `EvaluationRecord` with metric-specific applicability and optional callbacks."""
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerRelevancy,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
    )

    scores: dict[str, float | None] = dict(rec.ragas_scores)
    statuses: dict[str, str] = dict(rec.ragas_status)
    errors: dict[str, str] = dict(rec.ragas_errors)

    ragas_llm = None
    ragas_emb = None

    def _ensure_wrappers() -> tuple[Any, Any]:
        nonlocal ragas_llm, ragas_emb
        if ragas_llm is None:
            ragas_llm = LangchainLLMWrapper(chat_model)
            ragas_emb = LangchainEmbeddingsWrapper(
                LocalSentenceTransformerEmbeddings(embedder)
            )
        return ragas_llm, ragas_emb

    def _build_metric(m_name: str, r_llm: Any, r_emb: Any) -> Any:
        if m_name == "faithfulness":
            return Faithfulness(llm=r_llm)
        if m_name == "answer_relevancy":
            return AnswerRelevancy(llm=r_llm, embeddings=r_emb)
        if m_name == "context_precision":
            return LLMContextPrecisionWithReference(llm=r_llm)
        if m_name == "context_recall":
            return LLMContextRecall(llm=r_llm)
        raise ValueError(f"Unsupported RAGAS metric: {m_name}")

    for m in metrics:
        existing_status = statuses.get(m)
        if skip_completed and existing_status == "evaluated":
            continue
        if skip_completed and existing_status == "inapplicable":
            continue
        if skip_completed and existing_status == "error" and not retry_failed:
            continue

        applicable, reason = classify_metric_applicability(rec, m)
        if not applicable:
            scores[m] = None
            statuses[m] = "inapplicable"
            errors[m] = reason
            if on_metric_complete is not None:
                on_metric_complete(
                    replace(rec, ragas_scores=dict(scores), ragas_status=dict(statuses), ragas_errors=dict(errors)),
                    m,
                )
            continue

        use_gen_ctx = m in GENERATION_RAGAS_METRICS
        try:
            r_llm, r_emb = _ensure_wrappers()
            sample = to_ragas_sample(rec, use_generation_context=use_gen_ctx)
            ds = EvaluationDataset(samples=[sample])
            metric_obj = _build_metric(m, r_llm, r_emb)
            res = evaluate(
                dataset=ds,
                metrics=[metric_obj],
                llm=r_llm,
                embeddings=r_emb,
                raise_exceptions=False,
                show_progress=False,
            )
            df = res.to_pandas()
            raw = _extract_metric_value(df, m)
            val, err = _clean_score(raw)
            if err is not None:
                scores[m] = None
                statuses[m] = "error"
                errors[m] = err
            else:
                scores[m] = val
                statuses[m] = "evaluated"
                errors.pop(m, None)
        except Exception as exc:
            scores[m] = None
            statuses[m] = "error"
            errors[m] = f"{type(exc).__name__}: {str(exc)[:200]}"

        if on_metric_complete is not None:
            on_metric_complete(
                replace(rec, ragas_scores=dict(scores), ragas_status=dict(statuses), ragas_errors=dict(errors)),
                m,
            )

    return replace(rec, ragas_scores=scores, ragas_status=statuses, ragas_errors=errors)


def evaluate_records_with_ragas(
    records: Sequence[EvaluationRecord],
    *,
    chat_model: LocalOllamaChatModel,
    embedder: LocalEmbedder,
    metrics: Sequence[str] = SUPPORTED_RAGAS_METRICS,
    skip_completed: bool = False,
    retry_failed: bool = True,
) -> list[EvaluationRecord]:
    """Run genuine local RAGAS metrics across a sequence of `EvaluationRecord` items."""
    return [
        evaluate_record_with_ragas(
            rec,
            chat_model=chat_model,
            embedder=embedder,
            metrics=metrics,
            skip_completed=skip_completed,
            retry_failed=retry_failed,
        )
        for rec in records
    ]
