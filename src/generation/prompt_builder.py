"""Prompt construction for the SA-RAG generation step.

Builds a structured prompt that combines:
- A system instruction (in English) that tells the LLM how to behave
- Retrieved financial document chunks as grounding context
- Public sentiment summary for the queried equity
- The user's original question

Public API
----------
build_prompt(query, retrieved_chunks, sentiment_summary) → str
"""

from typing import Optional


# ---------------------------------------------------------------------------
# System instruction
# ---------------------------------------------------------------------------
_SYSTEM_INSTRUCTION = (
    "You are a knowledgeable financial analyst specialising in Indonesian "
    "stocks listed on the Indonesia Stock Exchange (IDX). "
    "Answer the user's question in Bahasa Indonesia using only the information "
    "provided in the retrieved document excerpts and the public sentiment "
    "summary below. "
    "Be concise, accurate, and cite the source document when relevant. "
    "If the provided context is insufficient to answer the question, clearly "
    "state that you do not have enough information."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_retrieved_docs(retrieved_chunks: list[dict]) -> str:
    """Format retrieved document chunks as a numbered reference list.

    Args:
        retrieved_chunks: List of chunk dicts as returned by
            :class:`src.retrieval.retriever.FinancialRetriever`.

    Returns:
        Multi-line string with each chunk formatted as::

            [1] (source: <source_file>, equity: <equity>)
            <text>
    """
    if not retrieved_chunks:
        return "(Tidak ada dokumen yang ditemukan.)"

    lines: list[str] = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        source = chunk.get("source_file", "unknown")
        equity = chunk.get("equity", "?")
        text = chunk.get("text", "").strip()
        lines.append(f"[{i}] (sumber: {source}, saham: {equity})\n{text}")

    return "\n\n".join(lines)


def _format_sentiment_context(sentiment_summary: Optional[dict]) -> str:
    """Format the sentiment summary into the prescribed natural-language string.

    The output follows the pattern defined in the project spec::

        Sentimen publik BBCA 7 hari terakhir: Positif 60.0% | Netral 25.0% | Negatif 15.0% (100 tweet)

    Args:
        sentiment_summary: Dict as returned by
            :func:`src.sentiment.predict.aggregate_sentiment`, or ``None``.

    Returns:
        Formatted sentiment context string, or a fallback message if
        *sentiment_summary* is ``None`` or empty.
    """
    if not sentiment_summary:
        return "(Data sentimen tidak tersedia.)"

    equity = sentiment_summary.get("equity", "?")
    window = sentiment_summary.get("window_days", 7)
    pos = sentiment_summary.get("positive_pct", 0.0)
    neu = sentiment_summary.get("neutral_pct", 0.0)
    neg = sentiment_summary.get("negative_pct", 0.0)
    total = sentiment_summary.get("total_count", 0)

    tweet_word = "tweet" if total != 1 else "tweet"
    return (
        f"Sentimen publik {equity} {window} hari terakhir: "
        f"Positif {pos}% | Netral {neu}% | Negatif {neg}% ({total} {tweet_word})"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_prompt(
    query: str,
    retrieved_chunks: list[dict],
    sentiment_summary: Optional[dict] = None,
) -> str:
    """Assemble the full prompt for the LLM generator.

    The prompt structure is::

        === System Instruction ===
        <system>

        === Konteks Dokumen Keuangan ===
        <retrieved docs>

        === Konteks Sentimen Publik ===
        <sentiment context>

        === Pertanyaan Pengguna ===
        <query>

    Args:
        query: The user's investment question.
        retrieved_chunks: List of retrieved document chunk dicts.
        sentiment_summary: Optional dict from
            :func:`src.sentiment.predict.aggregate_sentiment`.

    Returns:
        Complete prompt string ready to send to the language model.
    """
    docs_section = _format_retrieved_docs(retrieved_chunks)
    sentiment_section = _format_sentiment_context(sentiment_summary)

    prompt = (
        "=== System Instruction ===\n"
        f"{_SYSTEM_INSTRUCTION}\n\n"
        "=== Konteks Dokumen Keuangan ===\n"
        f"{docs_section}\n\n"
        "=== Konteks Sentimen Publik ===\n"
        f"{sentiment_section}\n\n"
        "=== Pertanyaan Pengguna ===\n"
        f"{query}"
    )

    return prompt
