"""
Inference module for running sentiment predictions on new text.

Supports both classical ML models (with TF-IDF) and transformer models
(DistilBERT). Provides single-text and batch prediction capabilities.
"""

import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import joblib

from data_loader import load_config, clean_text
from preprocessing import TextPreprocessor, TfidfFeatureExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}


class ClassicalPredictor:
    """Predictor using classical ML model with TF-IDF features.

    Loads a saved classical model and TF-IDF vectorizer to perform
    inference on new review texts.

    Attributes:
        preprocessor: TextPreprocessor instance for text cleaning.
        tfidf: Loaded TF-IDF vectorizer.
        model: Loaded classical ML model.
    """

    def __init__(
        self,
        model_path: str,
        tfidf_path: str,
        config: Optional[dict] = None,
    ):
        """Initialize the predictor by loading model artifacts.

        Args:
            model_path: Path to the saved classifier (.joblib).
            tfidf_path: Path to the saved TF-IDF vectorizer (.joblib).
            config: Optional config dict for preprocessing settings.
        """
        from classical_model import SentimentClassifier

        self.model = SentimentClassifier.load(model_path)

        self.tfidf = TfidfFeatureExtractor()
        self.tfidf.load(tfidf_path)

        # Build preprocessor from config or use defaults
        if config:
            prep_cfg = config.get("preprocessing", {})
            self.preprocessor = TextPreprocessor(
                lowercase=prep_cfg.get("lowercase", True),
                remove_punctuation=prep_cfg.get("remove_punctuation", True),
                remove_stopwords=prep_cfg.get("remove_stopwords", True),
                lemmatize=prep_cfg.get("lemmatize", True),
            )
        else:
            self.preprocessor = TextPreprocessor()

        logger.info("Classical predictor initialized.")

    def predict(self, text: str) -> Dict[str, Union[str, float]]:
        """Predict sentiment for a single text.

        Args:
            text: Raw review text.

        Returns:
            Dictionary with 'label', 'confidence', and 'probabilities'.
        """
        # Clean and preprocess
        cleaned = clean_text(text)
        processed = self.preprocessor.preprocess(cleaned)

        # Vectorize
        features = self.tfidf.transform([processed])

        # Predict
        results = self.model.predict_with_labels(features)
        return results[0]

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Union[str, float]]]:
        """Predict sentiment for a batch of texts.

        Args:
            texts: List of raw review texts.

        Returns:
            List of prediction dictionaries.
        """
        cleaned = [clean_text(t) for t in texts]
        processed = self.preprocessor.preprocess_batch(cleaned)
        features = self.tfidf.transform(processed)
        return self.model.predict_with_labels(features)


class TransformerPredictor:
    """Predictor using fine-tuned DistilBERT model.

    Loads a saved transformer model for inference on new texts.

    Attributes:
        model: Loaded TransformerSentimentModel instance.
    """

    def __init__(self, model_dir: str, num_labels: int = 3):
        """Initialize by loading the fine-tuned transformer model.

        Args:
            model_dir: Directory containing saved model and tokenizer.
            num_labels: Number of sentiment classes.
        """
        from transformer_model import TransformerSentimentModel

        self.model = TransformerSentimentModel.load_model(model_dir, num_labels)
        logger.info("Transformer predictor initialized.")

    def predict(self, text: str) -> Dict[str, Union[str, float]]:
        """Predict sentiment for a single text.

        Args:
            text: Raw review text.

        Returns:
            Dictionary with 'label', 'confidence', and 'probabilities'.
        """
        results = self.model.predict([text])
        return results[0]

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Union[str, float]]]:
        """Predict sentiment for a batch of texts.

        Args:
            texts: List of raw review texts.

        Returns:
            List of prediction dictionaries.
        """
        return self.model.predict(texts)


def format_prediction(text: str, prediction: Dict[str, Union[str, float]]) -> str:
    """Format a single prediction result for display.

    Args:
        text: Original input text.
        prediction: Prediction dictionary from a predictor.

    Returns:
        Formatted string with the prediction details.
    """
    lines = [
        f"  Text:       \"{text[:80]}{'...' if len(text) > 80 else ''}\"",
        f"  Sentiment:  {prediction['label'].upper()}",
        f"  Confidence: {prediction['confidence']:.4f}",
    ]

    if "probabilities" in prediction:
        lines.append("  Probabilities:")
        for label, prob in sorted(prediction["probabilities"].items()):
            bar = "#" * int(prob * 30)
            lines.append(f"    {label:>10}: {prob:.4f} |{bar}")

    return "\n".join(lines)


def interactive_mode(predictor):
    """Run the predictor in interactive command-line mode.

    Continuously prompts the user for text input and displays
    sentiment predictions until 'quit' is entered.

    Args:
        predictor: A ClassicalPredictor or TransformerPredictor instance.
    """
    print("\n" + "=" * 60)
    print("  SENTIMENT ANALYZER - Interactive Mode")
    print("  Type a review and press Enter. Type 'quit' to exit.")
    print("=" * 60 + "\n")

    while True:
        try:
            text = input("Enter review: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if text.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if not text:
            print("Please enter some text.\n")
            continue

        prediction = predictor.predict(text)
        print()
        print(format_prediction(text, prediction))
        print()


def predict_from_file(predictor, input_path: str, output_path: Optional[str] = None):
    """Run predictions on all lines of a text file.

    Args:
        predictor: A ClassicalPredictor or TransformerPredictor instance.
        input_path: Path to the input file (one review per line).
        output_path: Optional path to save results.
    """
    import csv

    with open(input_path, "r", encoding="utf-8") as f:
        texts = [line.strip() for line in f if line.strip()]

    logger.info(f"Running predictions on {len(texts)} texts from {input_path}")
    predictions = predictor.predict_batch(texts)

    # Display results
    for text, pred in zip(texts, predictions):
        print(format_prediction(text, pred))
        print("-" * 40)

    # Save results if output path provided
    if output_path:
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["text", "label", "confidence"])
            writer.writeheader()
            for text, pred in zip(texts, predictions):
                writer.writerow({
                    "text": text,
                    "label": pred["label"],
                    "confidence": f"{pred['confidence']:.4f}",
                })
        logger.info(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run sentiment prediction on text")
    parser.add_argument(
        "--model-type", type=str, choices=["classical", "transformer"],
        default="classical", help="Type of model to use"
    )
    parser.add_argument(
        "--model-path", type=str, default="models/logistic_regression_model.joblib",
        help="Path to saved model (classical) or model directory (transformer)"
    )
    parser.add_argument(
        "--tfidf-path", type=str, default="models/tfidf_vectorizer.joblib",
        help="Path to saved TF-IDF vectorizer (classical only)"
    )
    parser.add_argument(
        "--config", type=str, default="config/config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--text", type=str, default=None,
        help="Single text to classify"
    )
    parser.add_argument(
        "--input-file", type=str, default=None,
        help="File with texts to classify (one per line)"
    )
    parser.add_argument(
        "--output-file", type=str, default=None,
        help="Output file for batch predictions"
    )
    parser.add_argument(
        "--interactive", action="store_true",
        help="Run in interactive mode"
    )
    args = parser.parse_args()

    config = load_config(args.config)

    # Initialize predictor
    if args.model_type == "classical":
        predictor = ClassicalPredictor(
            model_path=args.model_path,
            tfidf_path=args.tfidf_path,
            config=config,
        )
    else:
        predictor = TransformerPredictor(
            model_dir=args.model_path,
            num_labels=config["transformer"]["num_labels"],
        )

    # Run prediction
    if args.text:
        prediction = predictor.predict(args.text)
        print(format_prediction(args.text, prediction))
    elif args.input_file:
        predict_from_file(predictor, args.input_file, args.output_file)
    elif args.interactive:
        interactive_mode(predictor)
    else:
        # Default: demo with sample texts
        demo_texts = [
            "This product exceeded all my expectations! Absolutely love it.",
            "Complete garbage, it stopped working after one day.",
            "Decent product for the price, does the job adequately.",
        ]
        print("\n=== Sentiment Predictions (Demo) ===\n")
        for text in demo_texts:
            prediction = predictor.predict(text)
            print(format_prediction(text, prediction))
            print()
