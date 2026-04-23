"""Sentiment inference for Indonesian stock tweets using the fine-tuned IndoBERT model.

Public API
----------
predict_sentiment(texts)       → list of per-text prediction dicts
aggregate_sentiment(...)       → aggregated sentiment percentages for an equity
"""

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PATH = Path("models/indobert-sentiment")
ID2LABEL = {0: "positive", 1: "neutral", 2: "negative"}
MAX_LENGTH = 128


# ---------------------------------------------------------------------------
# Model loading (lazy singleton)
# ---------------------------------------------------------------------------
_classifier = None


def _get_classifier(model_path: Path = DEFAULT_MODEL_PATH):
    """Return (and cache) a HuggingFace text-classification pipeline.

    Heavy ML imports (torch, transformers) are deferred until first call so
    that ``aggregate_sentiment`` and other pure-logic helpers remain importable
    without requiring the full ML stack to be installed.

    Args:
        model_path: Directory containing the saved IndoBERT model.

    Returns:
        A HuggingFace ``pipeline`` object for sequence classification.
    """
    global _classifier
    if _classifier is None:
        import torch  # noqa: PLC0415
        from transformers import (  # noqa: PLC0415
            AutoModelForSequenceClassification,
            AutoTokenizer,
            pipeline as hf_pipeline,
        )

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Please run `python main.py train-sentiment` first."
            )
        device = 0 if torch.cuda.is_available() else -1
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
        _classifier = hf_pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device,
            top_k=None,  # return scores for all labels
            truncation=True,
            max_length=MAX_LENGTH,
        )
        logger.info("Loaded IndoBERT sentiment model from %s", model_path)
    return _classifier


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def predict_sentiment(
    texts: list[str],
    model_path: Path = DEFAULT_MODEL_PATH,
    batch_size: int = 32,
) -> list[dict]:
    """Predict sentiment for a list of Indonesian texts.

    Args:
        texts: List of raw Indonesian text strings (tweets / sentences).
        model_path: Path to the saved IndoBERT model directory.
        batch_size: Inference batch size.

    Returns:
        List of dicts, one per input text, each with:

        * ``text``       – original input text
        * ``label``      – predicted sentiment (``"positive"`` | ``"neutral"`` | ``"negative"``)
        * ``confidence`` – probability assigned to the predicted class (float in [0, 1])
    """
    if not texts:
        return []

    clf = _get_classifier(model_path)

    results: list[dict] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        raw_outputs = clf(batch)
        for text, label_scores in zip(batch, raw_outputs):
            best = max(label_scores, key=lambda x: x["score"])
            results.append(
                {
                    "text": text,
                    "label": best["label"],
                    "confidence": float(best["score"]),
                }
            )

    return results


def aggregate_sentiment(
    predictions: list[dict],
    equity_code: str,
    window_days: int = 7,
    reference_date: Optional[datetime] = None,
) -> dict:
    """Aggregate sentiment predictions into percentage breakdown for an equity.

    If each prediction dict contains a ``"timestamp"`` field (ISO-8601 string or
    ``datetime`` object), only predictions within ``window_days`` before
    ``reference_date`` are counted.  When no timestamps are present, **all**
    supplied predictions are included in the aggregation.

    Args:
        predictions: List of prediction dicts as returned by :func:`predict_sentiment`.
            Each dict must have a ``"label"`` key; an optional ``"timestamp"`` key
            is used for time-window filtering.
        equity_code: IDX stock code (e.g. ``"BBCA"``).
        window_days: Number of days to look back from ``reference_date``.
        reference_date: The end of the time window.  Defaults to ``datetime.now(UTC)``.

    Returns:
        Dictionary with keys:

        * ``equity``        – the ``equity_code`` argument
        * ``positive_pct``  – percentage of positive predictions (float)
        * ``neutral_pct``   – percentage of neutral predictions (float)
        * ``negative_pct``  – percentage of negative predictions (float)
        * ``total_count``   – total number of predictions included
        * ``window_days``   – the ``window_days`` argument
    """
    if reference_date is None:
        reference_date = datetime.now(timezone.utc)
    cutoff = reference_date - timedelta(days=window_days)

    filtered: list[dict] = []
    for pred in predictions:
        ts = pred.get("timestamp")
        if ts is None:
            filtered.append(pred)
        else:
            if isinstance(ts, str):
                try:
                    ts = datetime.fromisoformat(ts)
                except ValueError:
                    filtered.append(pred)
                    continue
            # Make timezone-aware if naive
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if ts >= cutoff:
                filtered.append(pred)

    total = len(filtered)
    if total == 0:
        return {
            "equity": equity_code,
            "positive_pct": 0.0,
            "neutral_pct": 0.0,
            "negative_pct": 0.0,
            "total_count": 0,
            "window_days": window_days,
        }

    counts = {"positive": 0, "neutral": 0, "negative": 0}
    for pred in filtered:
        label = pred.get("label", "neutral")
        if label in counts:
            counts[label] += 1

    return {
        "equity": equity_code,
        "positive_pct": round(counts["positive"] / total * 100, 2),
        "neutral_pct": round(counts["neutral"] / total * 100, 2),
        "negative_pct": round(counts["negative"] / total * 100, 2),
        "total_count": total,
        "window_days": window_days,
    }
