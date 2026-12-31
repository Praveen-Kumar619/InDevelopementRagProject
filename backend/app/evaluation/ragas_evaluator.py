"""Genuine local-first RAGAS integration (ragas==0.4.4) with zero hosted APIs."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from langchain_core.embeddings import Embeddings

from app.embeddings.embedder import LocalEmbedder
from app.evaluation.records import EvaluationRecord
from app.generation.langchain_ollama import LocalOllamaChatModel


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
    if val is None:
        return None, "missing_score"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None, f"non_numeric_score:{val!r}"
    if not math.isfinite(f):
        return None, "non_finite_score"
    return round(f, 4), None


def evaluate_records_with_ragas(
    records: Sequence[EvaluationRecord],
    *,
    chat_model: LocalOllamaChatModel,
    embedder: LocalEmbedder,
    metrics: Sequence[str] = (
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
    ),
) -> list[EvaluationRecord]:
    """Run genuine local RAGAS metrics without any external API keys or fallbacks.

    - `faithfulness` & `answer_relevancy` use `generation_contexts` (exact prompt inputs).
    - `context_precision` & `context_recall` use `retrieved_contexts` (rank-ordered).
    - Unsupported/abstained records or failures are recorded explicitly as `None` + error
      reason rather than fabricated `0.0` or `1.0` values.
    """
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        AnswerRelevancy,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
    )

    ragas_llm = LangchainLLMWrapper(chat_model)
    ragas_emb = LangchainEmbeddingsWrapper(LocalSentenceTransformerEmbeddings(embedder))

    gen_metric_map = {
        "faithfulness": lambda: Faithfulness(llm=ragas_llm),
        "answer_relevancy": lambda: AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb),
    }
    ret_metric_map = {
        "context_precision": lambda: LLMContextPrecisionWithReference(llm=ragas_llm),
        "context_recall": lambda: LLMContextRecall(llm=ragas_llm),
    }

    updated: list[EvaluationRecord] = []
    for rec in records:
        scores: dict[str, float | None] = dict(rec.ragas_scores)
        errors: dict[str, str] = dict(rec.ragas_errors)

        if not rec.answerable or rec.abstained or not (rec.answer or "").strip():
            for m in metrics:
                scores[m] = None
                errors[m] = "not_applicable_abstained_or_unsupported"
            updated.append(replace(rec, ragas_scores=scores, ragas_errors=errors))
            continue

        # 1. Generation-context metrics (faithfulness, answer_relevancy)
        for m in metrics:
            if m in gen_metric_map:
                if not rec.generation_contexts:
                    scores[m] = None
                    errors[m] = "missing_generation_contexts"
                    continue
                try:
                    sample = to_ragas_sample(rec, use_generation_context=True)
                    ds = EvaluationDataset(samples=[sample])
                    res = evaluate(
                        dataset=ds,
                        metrics=[gen_metric_map[m]()],
                        llm=ragas_llm,
                        embeddings=ragas_emb,
                        raise_exceptions=False,
                        show_progress=False,
                    )
                    df = res.to_pandas()
                    raw = df.iloc[0].get(m)
                    val, err = _clean_score(raw)
                    scores[m] = val
                    if err:
                        errors[m] = err
                except Exception as exc:
                    scores[m] = None
                    errors[m] = f"{type(exc).__name__}: {str(exc)[:180]}"

            elif m in ret_metric_map:
                if not rec.retrieved_contexts or not rec.reference_answer:
                    scores[m] = None
                    errors[m] = "missing_retrieved_contexts_or_reference"
                    continue
                try:
                    sample = to_ragas_sample(rec, use_generation_context=False)
                    ds = EvaluationDataset(samples=[sample])
                    res = evaluate(
                        dataset=ds,
                        metrics=[ret_metric_map[m]()],
                        llm=ragas_llm,
                        embeddings=ragas_emb,
                        raise_exceptions=False,
                        show_progress=False,
                    )
                    df = res.to_pandas()
                    col_candidates = [c for c in df.columns if m in c or c == m]
                    raw = df.iloc[0].get(col_candidates[0]) if col_candidates else None
                    val, err = _clean_score(raw)
                    scores[m] = val
                    if err:
                        errors[m] = err
                except Exception as exc:
                    scores[m] = None
                    errors[m] = f"{type(exc).__name__}: {str(exc)[:180]}"
            else:
                scores[m] = None
                errors[m] = f"unsupported_metric:{m}"

        updated.append(replace(rec, ragas_scores=scores, ragas_errors=errors))
    return updated

