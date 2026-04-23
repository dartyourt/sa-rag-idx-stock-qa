"""PDF parsing and document chunking for the IDX financial knowledge base.

Public API
----------
parse_pdf(pdf_path)              → list of page text strings
chunk_documents(folder_path, equity_code)  → list of chunk dicts
"""

import logging
import re
from pathlib import Path
from typing import Optional

import pdfplumber
import tiktoken

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHUNK_SIZE_TOKENS = 1000
CHUNK_OVERLAP_TOKENS = 100
TIKTOKEN_ENCODING = "cl100k_base"  # compatible with text-embedding models

# Heuristic document-type mapping based on common IDX filename patterns
DOC_TYPE_KEYWORDS: dict[str, str] = {
    "annual": "annual_report",
    "laporan_tahunan": "annual_report",
    "financial_statement": "financial_statement",
    "laporan_keuangan": "financial_statement",
    "prospectus": "prospectus",
    "prospektus": "prospectus",
    "company_profile": "company_profile",
    "profil": "company_profile",
}


# ---------------------------------------------------------------------------
# PDF parsing
# ---------------------------------------------------------------------------

def parse_pdf(pdf_path: str) -> list[str]:
    """Extract text from each page of a PDF file.

    Args:
        pdf_path: Absolute or relative path to a PDF file.

    Returns:
        List of strings, one element per page, with whitespace normalised.
        Pages that yield no extractable text are represented as empty strings.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            raw = page.extract_text() or ""
            # Normalise whitespace
            text = re.sub(r"\s+", " ", raw).strip()
            pages.append(text)

    logger.info("Parsed %d pages from %s", len(pages), pdf_path)
    return pages


# ---------------------------------------------------------------------------
# Chunking helpers
# ---------------------------------------------------------------------------

def _infer_doc_type(filename: str) -> str:
    """Infer a document type label from the filename.

    Args:
        filename: Basename of the source file.

    Returns:
        A short document type string (e.g. ``"annual_report"``).
    """
    lower = filename.lower()
    for keyword, doc_type in DOC_TYPE_KEYWORDS.items():
        if keyword in lower:
            return doc_type
    return "unknown"


def _token_count(text: str, enc: tiktoken.Encoding) -> int:
    """Return the number of tokens in *text* using *enc*.

    Args:
        text: Input text string.
        enc: Tiktoken encoding object.

    Returns:
        Token count (int).
    """
    return len(enc.encode(text))


def _split_into_chunks(
    text: str,
    enc: tiktoken.Encoding,
    chunk_size: int = CHUNK_SIZE_TOKENS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
) -> list[str]:
    """Split *text* into overlapping token-level chunks.

    The text is first tokenised; the token sequence is then sliced into
    windows of ``chunk_size`` tokens that advance by ``chunk_size - overlap``
    tokens at a time.

    Args:
        text: Full text to split.
        enc: Tiktoken encoding object.
        chunk_size: Maximum number of tokens per chunk.
        overlap: Number of overlapping tokens between consecutive chunks.

    Returns:
        List of decoded text chunks.
    """
    tokens = enc.encode(text)
    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(tokens), step):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(tokens):
            break
    return chunks


# ---------------------------------------------------------------------------
# Public chunking API
# ---------------------------------------------------------------------------

def chunk_documents(
    folder_path: str,
    equity_code: str,
    chunk_size: int = CHUNK_SIZE_TOKENS,
    overlap: int = CHUNK_OVERLAP_TOKENS,
) -> list[dict]:
    """Parse all PDFs in *folder_path* and return token-level chunks.

    Recursively finds every ``*.pdf`` file under *folder_path*, extracts text
    via :func:`parse_pdf`, and splits each document into overlapping chunks
    using tiktoken.

    Args:
        folder_path: Directory containing PDF documents for the given equity.
        equity_code: IDX stock ticker (e.g. ``"BBCA"``).  Stored in each chunk.
        chunk_size: Maximum tokens per chunk (default 1 000).
        overlap: Overlapping tokens between adjacent chunks (default 100).

    Returns:
        List of dicts, one per chunk, each containing:

        * ``text``        – chunk text content
        * ``equity``      – the ``equity_code`` argument
        * ``doc_type``    – inferred document type string
        * ``source_file`` – basename of the source PDF
        * ``chunk_id``    – globally unique chunk identifier string
          (``"<equity>_<stem>_<idx>"``)
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    enc = tiktoken.get_encoding(TIKTOKEN_ENCODING)
    pdf_files = sorted(folder.rglob("*.pdf"))

    if not pdf_files:
        logger.warning("No PDF files found in %s", folder_path)
        return []

    all_chunks: list[dict] = []
    for pdf_path in pdf_files:
        source_file = pdf_path.name
        doc_type = _infer_doc_type(source_file)
        pages = parse_pdf(str(pdf_path))
        full_text = " ".join(p for p in pages if p)

        raw_chunks = _split_into_chunks(full_text, enc, chunk_size=chunk_size, overlap=overlap)
        for idx, chunk_text in enumerate(raw_chunks):
            chunk_id = f"{equity_code}_{pdf_path.stem}_{idx}"
            all_chunks.append(
                {
                    "text": chunk_text,
                    "equity": equity_code,
                    "doc_type": doc_type,
                    "source_file": source_file,
                    "chunk_id": chunk_id,
                }
            )

        logger.info(
            "Chunked %s → %d chunks (equity=%s, doc_type=%s)",
            source_file,
            len(raw_chunks),
            equity_code,
            doc_type,
        )

    logger.info("Total chunks for equity %s: %d", equity_code, len(all_chunks))
    return all_chunks
