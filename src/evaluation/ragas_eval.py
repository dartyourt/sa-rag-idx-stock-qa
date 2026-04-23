"""RAGAS-based evaluation for the SA-RAG system.

Evaluates one or more system variants on a set of QA pairs and aggregates
faithfulness, answer relevance, and per-category breakdowns.

Public API
----------
evaluate_system(...)    → dict with RAGAS scores
compare_systems(...)    → pandas DataFrame
"""

import logging
import os
from typing import Callable, Optional

import pandas as pd
from dotenv import load_dotenv
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from datasets import Dataset

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CATEGORIES = ["fundamental", "market_condition", "sentiment_dependent"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_system(
    qa_pair: dict,
    retriever,
    generator,
    sentiment_predictor: Optional[Callable] = None,
) -> dict:
    """Run a single QA pair through the retrieval–generation pipeline.

    Args:
        qa_pair: Dict with at minimum ``question`` and ``equity`` keys.
        retriever: Object with a ``retrieve(query, equity_filter)`` method.
        generator: Object with a ``generate(query, chunks, sentiment)`` method.
        sentiment_predictor: Optional callable that accepts a list of texts and
            returns a list of prediction dicts.  When provided a dummy tweet is
            run through it to produce a sentiment summary.  Pass ``None`` to
            disable sentiment augmentation.

    Returns:
        Dict with ``question``, ``answer``, ``contexts`` (list of strings),
        and ``ground_truth``.
    """
    question = qa_pair["question"]
    equity = qa_pair.get("equity")

    # Retrieve relevant chunks
    chunks = retriever.retrieve(question, equity_filter=equity)
    contexts = [c["text"] for c in chunks]

    # Optional sentiment summary
    sentiment_summary = None
    if sentiment_predictor is not None and equity:
        dummy_preds = sentiment_predictor([question])
        from src.sentiment.predict import aggregate_sentiment
        sentiment_summary = aggregate_sentiment(dummy_preds, equity_code=equity)

    # Generate answer
    result = generator.generate(question, chunks, sentiment_summary)
    answer = result.get("answer", "")

    return {
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": qa_pair.get("ground_truth", ""),
        "category": qa_pair.get("category", "unknown"),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def evaluate_system(
    system_name: str,
    qa_pairs: list[dict],
    retriever,
    generator,
    sentiment_predictor: Optional[Callable] = None,
) -> dict:
    """Evaluate a single SA-RAG system variant using RAGAS metrics.

    Runs every QA pair through the supplied retriever and generator, then
    scores the batch with RAGAS (faithfulness + answer relevancy).  Results
    are additionally broken down by question category.

    Args:
        system_name: Human-readable label for this system (e.g. ``"SA-RAG"``).
        qa_pairs: List of QA-pair dicts as returned by
            :func:`src.evaluation.qa_dataset.load_qa_pairs`.
        retriever: :class:`src.retrieval.retriever.FinancialRetriever` instance
            (or any object exposing a compatible ``retrieve`` method).
        generator: :class:`src.generation.generator.SARAGGenerator` instance
            (or any object exposing a compatible ``generate`` method).
        sentiment_predictor: Optional callable accepting ``list[str]`` and
            returning ``list[dict]`` prediction dicts (as from
            :func:`src.sentiment.predict.predict_sentiment`).

    Returns:
        Dict with keys:

        * ``system``            – the ``system_name`` argument
        * ``faithfulness``      – mean faithfulness score across all QA pairs
        * ``answer_relevance``  – mean answer relevancy score across all QA pairs
        * ``per_category``      – dict mapping each category to its own
          ``faithfulness`` / ``answer_relevance`` scores
    """
    logger.info("Evaluating system: %s on %d QA pairs …", system_name, len(qa_pairs))

    all_rows: list[dict] = []
    for qa_pair in qa_pairs:
        try:
            row = _run_system(qa_pair, retriever, generator, sentiment_predictor)
            all_rows.append(row)
        except Exception as exc:  # noqa: BLE001
            logger.warning("QA pair failed: %s – %s", qa_pair.get("question", "?"), exc)

    if not all_rows:
        logger.error("No QA pairs were evaluated successfully.")
        return {
            "system": system_name,
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "per_category": {},
        }

    # Build RAGAS dataset
    ragas_data = {
        "question": [r["question"] for r in all_rows],
        "answer": [r["answer"] for r in all_rows],
        "contexts": [r["contexts"] for r in all_rows],
        "ground_truth": [r["ground_truth"] for r in all_rows],
    }
    dataset = Dataset.from_dict(ragas_data)

    scores = evaluate(dataset, metrics=[faithfulness, answer_relevancy])
    global_faith = float(scores["faithfulness"])
    global_rel = float(scores["answer_relevancy"])

    # Per-category breakdown
    per_category: dict[str, dict] = {}
    for category in CATEGORIES:
        cat_rows = [r for r in all_rows if r.get("category") == category]
        if not cat_rows:
            continue
        cat_data = {
            "question": [r["question"] for r in cat_rows],
            "answer": [r["answer"] for r in cat_rows],
            "contexts": [r["contexts"] for r in cat_rows],
            "ground_truth": [r["ground_truth"] for r in cat_rows],
        }
        cat_dataset = Dataset.from_dict(cat_data)
        cat_scores = evaluate(cat_dataset, metrics=[faithfulness, answer_relevancy])
        per_category[category] = {
            "faithfulness": float(cat_scores["faithfulness"]),
            "answer_relevance": float(cat_scores["answer_relevancy"]),
            "count": len(cat_rows),
        }

    return {
        "system": system_name,
        "faithfulness": global_faith,
        "answer_relevance": global_rel,
        "per_category": per_category,
    }


def compare_systems(results_list: list[dict]) -> pd.DataFrame:
    """Build a comparison DataFrame from multiple :func:`evaluate_system` results.

    Args:
        results_list: List of result dicts as returned by :func:`evaluate_system`.

    Returns:
        :class:`pandas.DataFrame` with one row per system and columns:

        * ``system``
        * ``faithfulness``
        * ``answer_relevance``
        * One column per category (e.g. ``faithfulness_fundamental``)
    """
    rows: list[dict] = []
    for result in results_list:
        row: dict = {
            "system": result["system"],
            "faithfulness": result.get("faithfulness", float("nan")),
            "answer_relevance": result.get("answer_relevance", float("nan")),
        }
        for cat, cat_scores in result.get("per_category", {}).items():
            row[f"faithfulness_{cat}"] = cat_scores.get("faithfulness", float("nan"))
            row[f"answer_relevance_{cat}"] = cat_scores.get("answer_relevance", float("nan"))
        rows.append(row)

    df = pd.DataFrame(rows)
    return df
