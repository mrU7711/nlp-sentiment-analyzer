"""
Data loading and text cleaning module for the sentiment analysis pipeline.

Handles reading review datasets from CSV files, performing basic text cleaning,
and splitting data into training and testing sets.
"""

import re
import logging
from pathlib import Path
from typing import Tuple, Optional

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load configuration from YAML file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Dictionary containing configuration parameters.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    logger.info(f"Configuration loaded from {config_path}")
    return config


def clean_text(text: str) -> str:
    """Perform basic text cleaning on a single review string.

    Operations performed:
        - Strip leading/trailing whitespace
        - Remove URLs
        - Remove HTML tags
        - Remove excessive whitespace
        - Remove special unicode characters

    Args:
        text: Raw review text.

    Returns:
        Cleaned text string.
    """
    if not isinstance(text, str):
        return ""

    # Strip whitespace
    text = text.strip()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", "", text)

    # Remove special unicode characters (keep basic punctuation)
    text = re.sub(r"[^\x00-\x7F]+", "", text)

    # Normalize whitespace (collapse multiple spaces into one)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def encode_labels(labels: pd.Series, label_mapping: Optional[dict] = None) -> pd.Series:
    """Convert string sentiment labels to numeric encoding.

    Args:
        labels: Series of string labels (e.g., 'positive', 'negative', 'neutral').
        label_mapping: Optional dictionary mapping label strings to integers.

    Returns:
        Series of integer-encoded labels.
    """
    if label_mapping is None:
        label_mapping = {"negative": 0, "neutral": 1, "positive": 2}

    encoded = labels.map(label_mapping)

    unmapped = encoded.isna().sum()
    if unmapped > 0:
        logger.warning(f"{unmapped} labels could not be mapped and will be dropped.")
        encoded = encoded.dropna()

    return encoded.astype(int)


def load_dataset(
    data_path: str,
    text_column: str = "review",
    label_column: str = "sentiment",
    clean: bool = True,
) -> pd.DataFrame:
    """Load a review dataset from a CSV file.

    Args:
        data_path: Path to the CSV file.
        text_column: Name of the column containing review text.
        label_column: Name of the column containing sentiment labels.
        clean: Whether to apply text cleaning.

    Returns:
        DataFrame with cleaned text and labels.
    """
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    df = pd.read_csv(data_path)
    logger.info(f"Loaded dataset with {len(df)} samples from {data_path}")

    # Validate required columns
    for col in [text_column, label_column]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in dataset. Available: {list(df.columns)}")

    # Drop rows with missing values in critical columns
    initial_len = len(df)
    df = df.dropna(subset=[text_column, label_column])
    dropped = initial_len - len(df)
    if dropped > 0:
        logger.warning(f"Dropped {dropped} rows with missing values.")

    # Apply text cleaning
    if clean:
        df[text_column] = df[text_column].apply(clean_text)
        logger.info("Text cleaning applied.")

    # Log label distribution
    label_dist = df[label_column].value_counts()
    logger.info(f"Label distribution:\n{label_dist}")

    return df


def prepare_splits(
    df: pd.DataFrame,
    text_column: str = "review",
    label_column: str = "sentiment",
    test_size: float = 0.2,
    random_state: int = 42,
    encode: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split dataset into training and testing sets.

    Args:
        df: DataFrame containing text and label columns.
        text_column: Name of the text column.
        label_column: Name of the label column.
        test_size: Proportion of data to use for testing.
        random_state: Random seed for reproducibility.
        encode: Whether to encode labels as integers.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    texts = df[text_column].values
    labels = df[label_column]

    if encode:
        labels = encode_labels(labels)

    labels = labels.values

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state, stratify=labels
    )

    logger.info(f"Data split: {len(X_train)} train / {len(X_test)} test samples")
    return X_train, X_test, y_train, y_test


def load_and_prepare(config_path: str = "config/config.yaml") -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convenience function that loads config, dataset, and prepares splits.

    Args:
        config_path: Path to configuration YAML.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    config = load_config(config_path)
    data_cfg = config["data"]

    df = load_dataset(
        data_path=data_cfg["raw_path"],
        text_column=data_cfg["text_column"],
        label_column=data_cfg["label_column"],
    )

    X_train, X_test, y_train, y_test = prepare_splits(
        df,
        text_column=data_cfg["text_column"],
        label_column=data_cfg["label_column"],
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
    )

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_prepare()
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Sample review: {X_train[0][:100]}...")
    print(f"Sample label: {y_train[0]}")
