"""Fine-tune IndoBERT for 3-class sentiment classification on the ID-SMSA dataset.

This module handles:
- Loading and splitting the ID-SMSA dataset (80/10/10)
- Optional back-translation augmentation (Indonesian → English → Indonesian)
- Fine-tuning indobenchmark/indobert-base-p1 with HuggingFace Trainer API
- Saving the fine-tuned model to models/indobert-sentiment/
- Reporting accuracy and macro F1 on the test split
"""

import os
import random
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    pipeline,
)
from datasets import Dataset

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LABEL2ID = {"positive": 0, "neutral": 1, "negative": 2}
ID2LABEL = {0: "positive", 1: "neutral", 2: "negative"}

BASE_MODEL = "indobenchmark/indobert-base-p1"
TRANSLATE_ID_EN = "Helsinki-NLP/opus-mt-id-en"
TRANSLATE_EN_ID = "Helsinki-NLP/opus-mt-en-id"

DATA_PATH = Path("data/raw/id_smsa/ID-SMSA.csv")
MODEL_OUTPUT_DIR = Path("models/indobert-sentiment")

MAX_LENGTH = 128
BATCH_SIZE = 16
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5
SEED = 42


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int = SEED) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset_csv(path: Path) -> pd.DataFrame:
    """Load the ID-SMSA CSV file and normalise column names/labels.

    Args:
        path: Path to ID-SMSA.csv.

    Returns:
        DataFrame with columns ``text`` (str) and ``label`` (int).
    """
    df = pd.read_csv(path)

    # Normalise column names (the CSV may use 'Tweet'/'Sentiment' or similar)
    df.columns = [c.lower().strip() for c in df.columns]

    text_col = next(
        (c for c in df.columns if c in {"text", "tweet", "content", "sentence"}),
        df.columns[0],
    )
    label_col = next(
        (c for c in df.columns if c in {"label", "sentiment", "class"}),
        df.columns[1],
    )

    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    df["text"] = df["text"].astype(str).str.strip()

    # Map string labels → int if necessary
    if df["label"].dtype == object:
        df["label"] = df["label"].str.lower().str.strip().map(LABEL2ID)

    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    logger.info("Loaded %d samples from %s", len(df), path)
    return df


def back_translate(
    texts: list[str],
    batch_size: int = 16,
) -> list[str]:
    """Apply back-translation augmentation (Indonesian → English → Indonesian).

    Args:
        texts: List of Indonesian texts to augment.
        batch_size: Translation batch size.

    Returns:
        List of back-translated (augmented) Indonesian texts.
    """
    logger.info("Loading translation pipelines for back-translation …")
    id_to_en = pipeline("translation", model=TRANSLATE_ID_EN, device=-1)
    en_to_id = pipeline("translation", model=TRANSLATE_EN_ID, device=-1)

    augmented: list[str] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        en_texts = [t["translation_text"] for t in id_to_en(batch, max_length=256)]
        id_texts = [t["translation_text"] for t in en_to_id(en_texts, max_length=256)]
        augmented.extend(id_texts)
        logger.debug("Back-translated batch %d/%d", i // batch_size + 1, (len(texts) - 1) // batch_size + 1)

    return augmented


def augment_training_data(
    df_train: pd.DataFrame,
    augment_fraction: float = 0.3,
) -> pd.DataFrame:
    """Augment a fraction of the training data with back-translation.

    Args:
        df_train: Training DataFrame with ``text`` and ``label`` columns.
        augment_fraction: Fraction of training rows to augment (default 0.3).

    Returns:
        Extended DataFrame containing original + augmented rows.
    """
    sample = df_train.sample(frac=augment_fraction, random_state=SEED)
    logger.info("Augmenting %d training samples via back-translation …", len(sample))
    augmented_texts = back_translate(sample["text"].tolist())
    aug_df = pd.DataFrame({"text": augmented_texts, "label": sample["label"].values})
    return pd.concat([df_train, aug_df], ignore_index=True)


# ---------------------------------------------------------------------------
# Tokenisation helpers
# ---------------------------------------------------------------------------

def tokenize_dataset(
    df: pd.DataFrame,
    tokenizer: AutoTokenizer,
    max_length: int = MAX_LENGTH,
) -> Dataset:
    """Convert a DataFrame to a HuggingFace Dataset with tokenised inputs.

    Args:
        df: DataFrame with ``text`` and ``label`` columns.
        tokenizer: Tokeniser compatible with the fine-tuning model.
        max_length: Maximum sequence length for tokenisation.

    Returns:
        HuggingFace ``Dataset`` ready for the ``Trainer``.
    """
    dataset = Dataset.from_pandas(df[["text", "label"]])

    def _tokenize(batch: dict) -> dict:
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    dataset = dataset.map(_tokenize, batched=True)
    dataset = dataset.rename_column("label", "labels")
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return dataset


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(eval_pred) -> dict:
    """Compute accuracy and macro-F1 for Trainer evaluation.

    Args:
        eval_pred: ``EvalPrediction`` namedtuple from HuggingFace Trainer.

    Returns:
        Dictionary with ``accuracy`` and ``f1_macro`` keys.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="macro")
    return {"accuracy": acc, "f1_macro": f1}


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def train(
    data_path: Path = DATA_PATH,
    output_dir: Path = MODEL_OUTPUT_DIR,
    use_augmentation: bool = False,
    augment_fraction: float = 0.3,
    num_epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    max_length: int = MAX_LENGTH,
    seed: int = SEED,
) -> None:
    """Fine-tune IndoBERT on the ID-SMSA sentiment dataset.

    Steps:
    1. Load ID-SMSA.csv and split 80/10/10 (train/val/test).
    2. (Optional) Augment training set with back-translation.
    3. Tokenise all splits.
    4. Fine-tune with HuggingFace Trainer.
    5. Evaluate on the test set and log accuracy + macro F1.
    6. Save the fine-tuned model and tokeniser to ``output_dir``.

    Args:
        data_path: Path to ID-SMSA.csv.
        output_dir: Directory to save the fine-tuned model.
        use_augmentation: Whether to apply back-translation augmentation.
        augment_fraction: Fraction of training data to augment.
        num_epochs: Number of training epochs.
        batch_size: Per-device train/eval batch size.
        learning_rate: AdamW learning rate.
        max_length: Tokeniser maximum sequence length.
        seed: Random seed for reproducibility.
    """
    set_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    df = load_dataset_csv(Path(data_path))

    # 2. Split 80 / 10 / 10
    df_train, df_temp = train_test_split(df, test_size=0.2, random_state=seed, stratify=df["label"])
    df_val, df_test = train_test_split(df_temp, test_size=0.5, random_state=seed, stratify=df_temp["label"])
    logger.info("Split sizes — train: %d  val: %d  test: %d", len(df_train), len(df_val), len(df_test))

    # 3. Optional augmentation
    if use_augmentation:
        df_train = augment_training_data(df_train, augment_fraction=augment_fraction)
        logger.info("Training size after augmentation: %d", len(df_train))

    # 4. Tokenise
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    train_dataset = tokenize_dataset(df_train, tokenizer, max_length)
    val_dataset = tokenize_dataset(df_val, tokenizer, max_length)
    test_dataset = tokenize_dataset(df_test, tokenizer, max_length)

    # 5. Model
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABEL2ID),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    # 6. Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_dir=str(output_dir / "logs"),
        logging_steps=50,
        seed=seed,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # 7. Train
    trainer.train()

    # 8. Test evaluation
    test_results = trainer.evaluate(test_dataset)
    logger.info(
        "Test results — accuracy: %.4f  macro F1: %.4f",
        test_results.get("eval_accuracy", float("nan")),
        test_results.get("eval_f1_macro", float("nan")),
    )
    print(
        f"\n=== Test Evaluation ===\n"
        f"  Accuracy  : {test_results.get('eval_accuracy', float('nan')):.4f}\n"
        f"  Macro F1  : {test_results.get('eval_f1_macro', float('nan')):.4f}\n"
    )

    # 9. Save model
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    logger.info("Model saved to %s", output_dir)


if __name__ == "__main__":
    train()
