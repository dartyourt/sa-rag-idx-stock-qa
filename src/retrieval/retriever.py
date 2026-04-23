"""Vector-store retriever for the IDX financial knowledge base.

Wraps a FAISS flat inner-product index and the associated chunk metadata
to provide a clean ``retrieve(query)`` interface.

Classes
-------
FinancialRetriever
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from src.retrieval.embedder import embed_query, load_index

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FinancialRetriever:
    """Top-k semantic retriever backed by a FAISS flat index.

    The index is built by :mod:`src.retrieval.embedder` and persisted to disk.
    Use :class:`FinancialRetriever` for inference; use the embedder module to
    build and save the index.

    Args:
        index_path: Directory containing ``faiss.index`` and ``chunks.pkl``
            (as produced by :func:`src.retrieval.embedder.save_index`).
        top_k: Number of chunks to return per query.

    Attributes:
        index_path (str): Path to the index directory.
        top_k (int): Default number of results to retrieve.
    """

    def __init__(self, index_path: str, top_k: int = 5) -> None:
        """Initialise the retriever by loading the FAISS index from disk.

        Args:
            index_path: Directory with the saved FAISS index and chunk metadata.
            top_k: Number of top results to return (default 5).
        """
        self.index_path = index_path
        self.top_k = top_k
        self._index, self._chunks = load_index(index_path)
        logger.info(
            "FinancialRetriever ready – %d chunks, top_k=%d",
            len(self._chunks),
            top_k,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        equity_filter: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> list[dict]:
        """Retrieve the most relevant document chunks for *query*.

        Embeds the query with the mE5 ``"query: "`` prefix, performs an
        inner-product (cosine) search against the FAISS index, and returns
        the top matches.  An optional equity filter restricts results to
        chunks whose ``equity`` field matches the given IDX ticker.

        Args:
            query: Natural-language question or search string.
            equity_filter: IDX ticker to restrict results (e.g. ``"BBCA"``).
                If ``None``, chunks from all equities are considered.
            top_k: Override the instance-level ``top_k`` for this call.

        Returns:
            List of up to ``top_k`` dicts, each containing:

            * ``text``        – chunk text
            * ``equity``      – IDX ticker of the source document
            * ``doc_type``    – document type label
            * ``source_file`` – source PDF filename
            * ``chunk_id``    – unique chunk identifier
            * ``score``       – cosine similarity score (float)
        """
        k = top_k if top_k is not None else self.top_k

        # Embed the query
        query_vec = embed_query(query).reshape(1, -1)

        # If filtering by equity, we over-fetch then filter
        fetch_k = k * 10 if equity_filter else k
        fetch_k = min(fetch_k, self._index.ntotal)

        scores, indices = self._index.search(query_vec, fetch_k)
        scores = scores[0].tolist()
        indices = indices[0].tolist()

        results: list[dict] = []
        for score, idx in zip(scores, indices):
            if idx < 0 or idx >= len(self._chunks):
                continue
            chunk = self._chunks[idx]
            if equity_filter and chunk.get("equity") != equity_filter:
                continue
            results.append(
                {
                    "text": chunk.get("text", ""),
                    "equity": chunk.get("equity", ""),
                    "doc_type": chunk.get("doc_type", ""),
                    "source_file": chunk.get("source_file", ""),
                    "chunk_id": chunk.get("chunk_id", ""),
                    "score": float(score),
                }
            )
            if len(results) >= k:
                break

        logger.debug(
            "Retrieved %d chunks for query=%r (equity_filter=%s)",
            len(results),
            query,
            equity_filter,
        )
        return results
