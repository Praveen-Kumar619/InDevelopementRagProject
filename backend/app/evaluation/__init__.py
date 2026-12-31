"""Phase 5 evaluation, genuine local RAGAS integration, and regression gating package."""

from app.evaluation.config import EvalConfig, RegressionThresholds
from app.evaluation.dataset import DATASET_VERSION, PHASE5_EVAL_DIR, ensure_phase5_dataset, validate_phase5_dataset
from app.evaluation.deterministic_metrics import aggregate_records, score_record_deterministic
from app.evaluation.ragas_evaluator import LocalSentenceTransformerEmbeddings, evaluate_records_with_ragas, to_ragas_sample
from app.evaluation.records import EvaluationRecord, FailureCategory, from_agentic_result, from_rag_answer
from app.evaluation.regression import RegressionIssue, check_regression

__all__ = [
    "DATASET_VERSION",
    "EvalConfig",
    "EvaluationRecord",
    "FailureCategory",
    "LocalSentenceTransformerEmbeddings",
    "PHASE5_EVAL_DIR",
    "RegressionIssue",
    "RegressionThresholds",
    "aggregate_records",
    "check_regression",
    "ensure_phase5_dataset",
    "evaluate_records_with_ragas",
    "from_agentic_result",
    "from_rag_answer",
    "score_record_deterministic",
    "to_ragas_sample",
    "validate_phase5_dataset",
]

