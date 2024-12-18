"""
Training pipeline for the sentiment analysis project.

Orchestrates the full training workflow for both classical ML models
(Naive Bayes, Logistic Regression, SVM with TF-IDF) and the
transformer-based model (DistilBERT fine-tuning).
"""

import os
import logging
import argparse
from pathlib import Path
from typing import Dict, Any

import numpy as np

from data_loader import load_config, load_dataset, prepare_splits
from preprocessing import TextPreprocessor, TfidfFeatureExtractor, build_preprocessing_pipeline
from classical_model import build_all_classifiers, SentimentClassifier
from evaluate import evaluate_model, generate_report

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def train_classical_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: dict,
) -> Dict[str, Dict[str, Any]]:
    """Train all classical ML models and evaluate them.

    Pipeline steps:
        1. Text preprocessing (lowercasing, stopword removal, lemmatization)
        2. TF-IDF feature extraction
        3. Train Naive Bayes, Logistic Regression, and SVM
        4. Evaluate each model and generate comparison report

    Args:
        X_train: Raw training texts.
        y_train: Training labels.
        X_test: Raw test texts.
        y_test: Test labels.
        config: Full configuration dictionary.

    Returns:
        Dictionary mapping model names to their evaluation results.
    """
    logger.info("=" * 60)
    logger.info("CLASSICAL ML TRAINING PIPELINE")
    logger.info("=" * 60)

    # Step 1: Build preprocessing pipeline
    preprocessor, tfidf_extractor = build_preprocessing_pipeline(config)

    # Step 2: Preprocess texts
    logger.info("Preprocessing training texts...")
    X_train_clean = preprocessor.preprocess_batch(X_train.tolist())
    X_test_clean = preprocessor.preprocess_batch(X_test.tolist())

    # Step 3: TF-IDF vectorization
    logger.info("Fitting TF-IDF vectorizer...")
    X_train_tfidf = tfidf_extractor.fit_transform(X_train_clean)
    X_test_tfidf = tfidf_extractor.transform(X_test_clean)

    # Step 4: Build and train classifiers
    classifiers = build_all_classifiers(config)
    results = {}

    for name, clf in classifiers.items():
        logger.info(f"\nTraining {name}...")
        clf.train(X_train_tfidf, y_train)

        # Evaluate
        y_pred = clf.predict(X_test_tfidf)
        metrics = evaluate_model(y_test, y_pred, model_name=name)
        results[name] = {"classifier": clf, "metrics": metrics}

        # Save model if configured
        if config["training"].get("save_model", False):
            save_dir = Path(config["training"]["model_save_path"])
            save_dir.mkdir(parents=True, exist_ok=True)
            model_path = save_dir / f"{name}_model.joblib"
            clf.save(str(model_path))

    # Save TF-IDF vectorizer
    if config["training"].get("save_model", False):
        save_dir = Path(config["training"]["model_save_path"])
        tfidf_path = save_dir / "tfidf_vectorizer.joblib"
        tfidf_extractor.save(str(tfidf_path))

    # Print comparison summary
    logger.info("\n" + "=" * 60)
    logger.info("CLASSICAL MODELS - COMPARISON SUMMARY")
    logger.info("=" * 60)
    for name, result in results.items():
        m = result["metrics"]
        logger.info(f"  {name:25s} | Accuracy: {m['accuracy']:.4f} | F1: {m['f1_weighted']:.4f}")

    best_name = max(results, key=lambda k: results[k]["metrics"]["f1_weighted"])
    logger.info(f"\n  Best model: {best_name} (F1 = {results[best_name]['metrics']['f1_weighted']:.4f})")

    return results


def train_transformer_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: dict,
) -> Dict[str, Any]:
    """Fine-tune DistilBERT for sentiment classification.

    Pipeline steps:
        1. Initialize pretrained DistilBERT model
        2. Prepare tokenized datasets
        3. Fine-tune with HuggingFace Trainer
        4. Evaluate on test set

    Args:
        X_train: Raw training texts.
        y_train: Training labels.
        X_test: Raw test texts.
        y_test: Test labels.
        config: Full configuration dictionary.

    Returns:
        Dictionary with training metrics and evaluation results.
    """
    from transformer_model import TransformerSentimentModel

    logger.info("=" * 60)
    logger.info("TRANSFORMER (DistilBERT) TRAINING PIPELINE")
    logger.info("=" * 60)

    transformer_cfg = config["transformer"]

    # Initialize model
    model = TransformerSentimentModel(
        model_name=transformer_cfg["model_name"],
        num_labels=transformer_cfg["num_labels"],
        max_length=transformer_cfg["max_length"],
    )

    # Train
    train_metrics = model.train(
        train_texts=X_train.tolist(),
        train_labels=y_train.tolist(),
        eval_texts=X_test.tolist(),
        eval_labels=y_test.tolist(),
        config=config,
    )

    # Evaluate on test set
    predictions = model.predict(X_test.tolist())
    y_pred = np.array([list(config["label_mapping"].values())[
        list(config["label_mapping"].keys()).index(p["label"])
    ] for p in predictions])

    metrics = evaluate_model(y_test, y_pred, model_name="DistilBERT")

    # Save model
    if config["training"].get("save_model", False):
        output_dir = transformer_cfg.get("output_dir", "models/distilbert-sentiment")
        model.save_model(output_dir)

    return {"model": model, "train_metrics": train_metrics, "eval_metrics": metrics}


def run_training(config_path: str = "config/config.yaml", approach: str = None):
    """Main training entry point.

    Args:
        config_path: Path to the configuration YAML file.
        approach: Training approach ('classical', 'transformer', or 'both').
                  If None, reads from config file.
    """
    config = load_config(config_path)

    if approach is None:
        approach = config["training"].get("approach", "classical")

    # Load and split data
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

    results = {}

    if approach in ("classical", "both"):
        classical_results = train_classical_models(X_train, y_train, X_test, y_test, config)
        results["classical"] = classical_results

    if approach in ("transformer", "both"):
        transformer_results = train_transformer_model(X_train, y_train, X_test, y_test, config)
        results["transformer"] = transformer_results

    # Generate final report
    logger.info("\n" + "=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)

    if "classical" in results:
        for name, r in results["classical"].items():
            report = generate_report(name, r["metrics"])
            print(report)

    if "transformer" in results:
        report = generate_report("DistilBERT", results["transformer"]["eval_metrics"])
        print(report)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train sentiment analysis models")
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to configuration YAML file"
    )
    parser.add_argument(
        "--approach", type=str, choices=["classical", "transformer", "both"],
        default=None, help="Training approach (overrides config)"
    )
    args = parser.parse_args()

    run_training(config_path=args.config, approach=args.approach)
