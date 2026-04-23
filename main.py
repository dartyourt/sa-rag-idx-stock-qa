"""SA-RAG CLI entry point.

Commands
--------
train-sentiment             Fine-tune IndoBERT on ID-SMSA dataset.
build-index --equity BBCA   Build FAISS index for one equity (or --all).
ask --query "..." --equity  Answer a question using SA-RAG.
evaluate --system all       Run B1 / B2 / SA-RAG evaluation comparison.

All configuration is loaded from a .env file.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants – configurable via .env
# ---------------------------------------------------------------------------
EQUITIES = ["BBCA", "BBRI", "TLKM", "ASII", "GOTO"]

DATA_DIR = Path(os.getenv("DATA_DIR", "data/raw/pdf"))
INDEX_DIR = Path(os.getenv("INDEX_DIR", "models/faiss-index"))
MODEL_DIR = Path(os.getenv("SENTIMENT_MODEL_DIR", "models/indobert-sentiment"))
QA_PATH = Path(os.getenv("QA_PATH", "evaluation/qa_pairs.json"))
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
TOP_K = int(os.getenv("TOP_K", "5"))


# ---------------------------------------------------------------------------
# Command implementations
# ---------------------------------------------------------------------------

def cmd_train_sentiment(args: argparse.Namespace) -> None:
    """Fine-tune IndoBERT on the ID-SMSA sentiment dataset."""
    from src.sentiment.train import train

    logger.info("Starting sentiment model training …")
    train(
        data_path=Path(os.getenv("SMSA_DATA_PATH", "data/raw/id_smsa/ID-SMSA.csv")),
        output_dir=MODEL_DIR,
        use_augmentation=args.augment,
    )
    logger.info("Training complete. Model saved to %s", MODEL_DIR)


def cmd_build_index(args: argparse.Namespace) -> None:
    """Parse PDFs and build a FAISS index for one or all equities."""
    from src.retrieval.chunker import chunk_documents
    from src.retrieval.embedder import build_faiss_index, embed_chunks, save_index

    equities = EQUITIES if args.all else [args.equity]

    all_chunks: list[dict] = []
    for equity in equities:
        equity_data_dir = DATA_DIR / equity
        if not equity_data_dir.exists():
            logger.warning("Data directory not found, skipping: %s", equity_data_dir)
            continue
        logger.info("Chunking documents for equity: %s", equity)
        chunks = chunk_documents(str(equity_data_dir), equity_code=equity)
        all_chunks.extend(chunks)
        logger.info("  → %d chunks for %s", len(chunks), equity)

    if not all_chunks:
        logger.error("No chunks were produced. Aborting index build.")
        sys.exit(1)

    logger.info("Embedding %d chunks …", len(all_chunks))
    embeddings = embed_chunks(all_chunks)

    logger.info("Building FAISS index …")
    index = build_faiss_index(embeddings)

    save_index(index, all_chunks, str(INDEX_DIR))
    logger.info("Index saved to %s", INDEX_DIR)


def cmd_ask(args: argparse.Namespace) -> None:
    """Answer a single investment question using SA-RAG."""
    from src.retrieval.retriever import FinancialRetriever
    from src.generation.generator import SARAGGenerator
    from src.sentiment.predict import aggregate_sentiment, predict_sentiment

    if not INDEX_DIR.exists():
        logger.error(
            "FAISS index not found at %s. Run `build-index` first.", INDEX_DIR
        )
        sys.exit(1)

    retriever = FinancialRetriever(str(INDEX_DIR), top_k=TOP_K)
    generator = SARAGGenerator(model=OPENAI_MODEL)

    query = args.query
    equity = args.equity or None

    # Retrieve relevant context
    chunks = retriever.retrieve(query, equity_filter=equity)

    # Sentiment summary (optional – skipped if model not found)
    sentiment_summary = None
    if equity and MODEL_DIR.exists():
        try:
            preds = predict_sentiment([query])
            sentiment_summary = aggregate_sentiment(preds, equity_code=equity)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Sentiment prediction skipped: %s", exc)

    # Generate
    result = generator.generate(query, chunks, sentiment_summary)

    print("\n" + "=" * 60)
    print(f"Pertanyaan : {query}")
    if equity:
        print(f"Saham      : {equity}")
    print("=" * 60)
    print(result["answer"])
    print("=" * 60)
    print(
        f"[model={result['model']}  prompt_tokens={result['prompt_tokens']}  "
        f"completion_tokens={result['completion_tokens']}]"
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Run RAGAS evaluation on B1, B2, and SA-RAG system variants."""
    from src.retrieval.retriever import FinancialRetriever
    from src.generation.generator import SARAGGenerator
    from src.sentiment.predict import predict_sentiment
    from src.evaluation.qa_dataset import load_qa_pairs, generate_stub_qa_pairs
    from src.evaluation.ragas_eval import compare_systems, evaluate_system

    # Load or generate QA pairs
    if not QA_PATH.exists():
        logger.info("QA pairs file not found – generating stub pairs …")
        generate_stub_qa_pairs(str(QA_PATH))
    qa_pairs = load_qa_pairs(str(QA_PATH))

    if not INDEX_DIR.exists():
        logger.error(
            "FAISS index not found at %s. Run `build-index` first.", INDEX_DIR
        )
        sys.exit(1)

    retriever = FinancialRetriever(str(INDEX_DIR), top_k=TOP_K)
    generator_no_sentiment = SARAGGenerator(model=OPENAI_MODEL)
    generator_with_sentiment = SARAGGenerator(model=OPENAI_MODEL)

    systems_to_run = args.system.lower()
    results: list[dict] = []

    # B1: Retrieval only (no sentiment)
    if systems_to_run in ("all", "b1"):
        logger.info("Running Baseline 1 (B1) – no sentiment …")
        b1 = evaluate_system(
            "B1-NoSentiment",
            qa_pairs,
            retriever,
            generator_no_sentiment,
            sentiment_predictor=None,
        )
        results.append(b1)

    # B2: Retrieval + static sentiment (all neutral)
    if systems_to_run in ("all", "b2"):
        def neutral_predictor(texts: list[str]) -> list[dict]:
            return [{"text": t, "label": "neutral", "confidence": 1.0} for t in texts]

        logger.info("Running Baseline 2 (B2) – static neutral sentiment …")
        b2 = evaluate_system(
            "B2-StaticSentiment",
            qa_pairs,
            retriever,
            generator_no_sentiment,
            sentiment_predictor=neutral_predictor,
        )
        results.append(b2)

    # SA-RAG: Retrieval + predicted sentiment
    if systems_to_run in ("all", "sa-rag"):
        logger.info("Running SA-RAG – predicted sentiment …")
        sarag = evaluate_system(
            "SA-RAG",
            qa_pairs,
            retriever,
            generator_with_sentiment,
            sentiment_predictor=predict_sentiment if MODEL_DIR.exists() else None,
        )
        results.append(sarag)

    # Compare and display
    df = compare_systems(results)
    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)
    print(df.to_string(index=False))
    print("=" * 70)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Build the argparse CLI parser.

    Returns:
        Configured :class:`argparse.ArgumentParser` instance.
    """
    parser = argparse.ArgumentParser(
        prog="sa-rag",
        description="Sentiment-Aware RAG for Indonesian Stock Investment QA",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # train-sentiment
    p_train = sub.add_parser("train-sentiment", help="Fine-tune IndoBERT on ID-SMSA")
    p_train.add_argument(
        "--augment",
        action="store_true",
        default=False,
        help="Apply back-translation augmentation to training data",
    )

    # build-index
    p_index = sub.add_parser("build-index", help="Build FAISS index from PDF documents")
    equity_group = p_index.add_mutually_exclusive_group(required=True)
    equity_group.add_argument(
        "--equity",
        choices=EQUITIES,
        help="IDX equity code to index",
    )
    equity_group.add_argument(
        "--all",
        action="store_true",
        default=False,
        help="Index all 5 equities",
    )

    # ask
    p_ask = sub.add_parser("ask", help="Ask an investment question")
    p_ask.add_argument("--query", required=True, help="Investment question (Bahasa Indonesia)")
    p_ask.add_argument("--equity", choices=EQUITIES, default=None, help="Filter by equity")

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Run RAGAS evaluation")
    p_eval.add_argument(
        "--system",
        default="all",
        choices=["all", "b1", "b2", "sa-rag"],
        help="Which system(s) to evaluate",
    )

    return parser


def main() -> None:
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "train-sentiment": cmd_train_sentiment,
        "build-index": cmd_build_index,
        "ask": cmd_ask,
        "evaluate": cmd_evaluate,
    }

    handler = dispatch.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    handler(args)


if __name__ == "__main__":
    main()
