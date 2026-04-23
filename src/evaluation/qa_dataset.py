"""QA dataset utilities for SA-RAG evaluation.

Loads QA pairs from a JSON file and provides a stub generator that creates
30 placeholder QA pairs covering all 5 IDX equities and 3 question categories.

Public API
----------
load_qa_pairs(path)        → list[dict]
generate_stub_qa_pairs()   → list[dict]  (and saves to evaluation/qa_pairs.json)
"""

import json
import logging
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_QA_PATH = Path("evaluation/qa_pairs.json")

EQUITIES = ["BBCA", "BBRI", "TLKM", "ASII", "GOTO"]
CATEGORIES = ["fundamental", "market_condition", "sentiment_dependent"]

# Stub question templates – 2 per category per equity = 6 per equity = 30 total
_QUESTION_TEMPLATES: dict[str, list[str]] = {
    "fundamental": [
        "Bagaimana pertumbuhan pendapatan {equity} pada tahun 2023?",
        "Berapa nilai aset total {equity} berdasarkan laporan keuangan terbaru?",
    ],
    "market_condition": [
        "Bagaimana kondisi pasar saham {equity} dalam 6 bulan terakhir?",
        "Apa faktor makro ekonomi yang paling mempengaruhi harga saham {equity}?",
    ],
    "sentiment_dependent": [
        "Bagaimana sentimen investor terhadap {equity} saat ini?",
        "Apakah mayoritas investor optimis atau pesimis terhadap prospek {equity}?",
    ],
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_qa_pairs(path: str = str(DEFAULT_QA_PATH)) -> list[dict]:
    """Load QA pairs from a JSON file.

    Args:
        path: Path to the JSON file containing QA pairs.

    Returns:
        List of QA-pair dicts.  Each dict is expected to contain at minimum:

        * ``id``           – integer identifier
        * ``equity``       – IDX ticker (e.g. ``"BBCA"``)
        * ``category``     – one of ``"fundamental"``, ``"market_condition"``,
          ``"sentiment_dependent"``
        * ``question``     – question text in Bahasa Indonesia
        * ``ground_truth`` – reference answer (may be empty for stub data)

    Raises:
        FileNotFoundError: If the file at *path* does not exist.
    """
    qa_path = Path(path)
    if not qa_path.exists():
        raise FileNotFoundError(
            f"QA pairs file not found: {qa_path}. "
            "Run generate_stub_qa_pairs() to create a stub file."
        )

    with open(qa_path, "r", encoding="utf-8") as f:
        pairs = json.load(f)

    logger.info("Loaded %d QA pairs from %s", len(pairs), qa_path)
    return pairs


def generate_stub_qa_pairs(
    output_path: str = str(DEFAULT_QA_PATH),
) -> list[dict]:
    """Generate 30 placeholder QA pairs and save them to *output_path*.

    Covers all combinations of 5 equities × 3 categories × 2 questions each
    (= 30 pairs total).  ``ground_truth`` is left as an empty string to be
    filled in manually or via annotation.

    Args:
        output_path: Where to write the JSON file (default
            ``evaluation/qa_pairs.json``).

    Returns:
        The generated list of 30 QA-pair dicts.
    """
    pairs: list[dict] = []
    qa_id = 1
    for equity in EQUITIES:
        for category in CATEGORIES:
            templates = _QUESTION_TEMPLATES[category]
            for question_template in templates:
                pairs.append(
                    {
                        "id": qa_id,
                        "equity": equity,
                        "category": category,
                        "question": question_template.format(equity=equity),
                        "ground_truth": "",
                    }
                )
                qa_id += 1

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pairs, f, ensure_ascii=False, indent=2)

    logger.info("Generated %d stub QA pairs → %s", len(pairs), out_path)
    return pairs
