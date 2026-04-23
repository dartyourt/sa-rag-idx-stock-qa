"""Embedding and FAISS index management for the IDX financial knowledge base.

Uses the multilingual-e5-large model (intfloat/multilingual-e5-large) with the
mE5 prefixing convention:
  - passages  → prefixed with ``"passage: "``
  - queries   → prefixed with ``"query: "`` (used in retriever.py)

Public API
----------
embed_chunks(chunks)                  → np.ndarray of shape (N, D)
build_faiss_index(embeddings)         → faiss.IndexFlatIP
save_index(index, chunks, path)       → None
load_index(path)                      → (faiss.IndexFlatIP, list[dict])
"""

import logging
import os
import pickle
from pathlib import Path
from typing import Union

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-large"
PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "
INDEX_FILE = "faiss.index"
CHUNKS_FILE = "chunks.pkl"

_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    """Lazily load (and cache) the sentence-transformer embedding model.

    Returns:
        Cached :class:`SentenceTransformer` instance.
    """
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL_NAME)
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def embed_chunks(
    chunks: list[dict],
    batch_size: int = 32,
    show_progress: bool = True,
) -> np.ndarray:
    """Generate embeddings for a list of document chunks.

    Each chunk's ``"text"`` field is prefixed with ``"passage: "`` as required
    by the mE5 specification before encoding.

    Args:
        chunks: List of chunk dicts (as produced by :mod:`src.retrieval.chunker`).
            Each dict must contain a ``"text"`` key.
        batch_size: Encoding batch size (trade-off between speed and memory).
        show_progress: Whether to display a tqdm progress bar.

    Returns:
        Numpy array of shape ``(len(chunks), embedding_dim)`` with ``float32``
        values.  Rows correspond 1-to-1 with the input ``chunks`` list.
    """
    if not chunks:
        raise ValueError("chunks list is empty – nothing to embed.")

    model = _get_model()
    texts = [PASSAGE_PREFIX + chunk["text"] for chunk in chunks]

    logger.info("Embedding %d chunks …", len(texts))
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,  # inner-product search → cosine similarity
        convert_to_numpy=True,
    )
    logger.info("Embeddings shape: %s", embeddings.shape)
    return embeddings.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string using the mE5 ``"query: "`` prefix.

    Args:
        query: User query text.

    Returns:
        1-D numpy array of shape ``(embedding_dim,)`` with ``float32`` values.
    """
    model = _get_model()
    embedding = model.encode(
        QUERY_PREFIX + query,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    return embedding.astype(np.float32)


# ---------------------------------------------------------------------------
# FAISS index
# ---------------------------------------------------------------------------

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Build a FAISS flat inner-product index from an embedding matrix.

    Because embeddings are L2-normalised, inner-product search is equivalent
    to cosine similarity search.

    Args:
        embeddings: Float32 numpy array of shape ``(N, D)``.

    Returns:
        A :class:`faiss.IndexFlatIP` containing all ``N`` vectors.
    """
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2-D array, got shape {embeddings.shape}")

    d = embeddings.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    logger.info("Built FAISS IndexFlatIP with %d vectors (dim=%d)", index.ntotal, d)
    return index


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_index(
    index: faiss.IndexFlatIP,
    chunks: list[dict],
    path: str,
) -> None:
    """Persist a FAISS index and its associated chunk metadata to disk.

    Writes two files inside ``path``:
    - ``faiss.index``  – the serialised FAISS index
    - ``chunks.pkl``   – pickled list of chunk dicts

    Args:
        index: FAISS index to save.
        chunks: List of chunk dicts corresponding to the indexed vectors.
        path: Directory path (created if it does not exist).
    """
    out_dir = Path(path)
    out_dir.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(out_dir / INDEX_FILE))
    with open(out_dir / CHUNKS_FILE, "wb") as f:
        pickle.dump(chunks, f)

    logger.info("Saved FAISS index (%d vectors) to %s", index.ntotal, out_dir)


def load_index(path: str) -> tuple[faiss.IndexFlatIP, list[dict]]:
    """Load a FAISS index and chunk metadata from disk.

    Args:
        path: Directory path previously used with :func:`save_index`.

    Returns:
        Tuple of ``(index, chunks)`` where *index* is the loaded
        :class:`faiss.IndexFlatIP` and *chunks* is the list of chunk dicts.

    Raises:
        FileNotFoundError: If ``faiss.index`` or ``chunks.pkl`` is missing.
    """
    index_path = Path(path) / INDEX_FILE
    chunks_path = Path(path) / CHUNKS_FILE

    if not index_path.exists():
        raise FileNotFoundError(f"FAISS index file not found: {index_path}")
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    index = faiss.read_index(str(index_path))
    with open(chunks_path, "rb") as f:
        chunks = pickle.load(f)

    logger.info("Loaded FAISS index with %d vectors from %s", index.ntotal, path)
    return index, chunks
