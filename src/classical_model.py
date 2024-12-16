"""
Classical machine learning models for sentiment classification.

Implements Naive Bayes, Logistic Regression, and SVM classifiers
with TF-IDF features for comparative sentiment analysis.
"""

import logging
from typing import Dict, Any, Optional

import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Label names for display
LABEL_NAMES = {0: "negative", 1: "neutral", 2: "positive"}


class SentimentClassifier:
    """Wrapper for classical ML sentiment classifiers.

    Supports three model types: Naive Bayes, Logistic Regression, and SVM.
    Provides a unified interface for training, prediction, and model persistence.

    Attributes:
        model_type: Type of classifier ('naive_bayes', 'logistic_regression', or 'svm').
        model: The underlying scikit-learn classifier instance.
        is_trained: Whether the model has been fitted on data.
    """

    SUPPORTED_MODELS = {"naive_bayes", "logistic_regression", "svm"}

    def __init__(self, model_type: str = "logistic_regression", params: Optional[Dict[str, Any]] = None):
        """Initialize classifier with specified model type and hyperparameters.

        Args:
            model_type: One of 'naive_bayes', 'logistic_regression', or 'svm'.
            params: Dictionary of hyperparameters for the chosen model.

        Raises:
            ValueError: If model_type is not supported.
        """
        if model_type not in self.SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model type: {model_type}. Choose from {self.SUPPORTED_MODELS}")

        self.model_type = model_type
        self.is_trained = False
        params = params or {}

        if model_type == "naive_bayes":
            self.model = MultinomialNB(
                alpha=params.get("alpha", 1.0),
            )
        elif model_type == "logistic_regression":
            self.model = LogisticRegression(
                C=params.get("C", 1.0),
                max_iter=params.get("max_iter", 1000),
                solver=params.get("solver", "lbfgs"),
                multi_class="multinomial",
                random_state=42,
                n_jobs=-1,
            )
        elif model_type == "svm":
            # LinearSVC wrapped with CalibratedClassifierCV for probability estimates
            base_svm = LinearSVC(
                C=params.get("C", 1.0),
                max_iter=params.get("max_iter", 5000),
                random_state=42,
            )
            self.model = CalibratedClassifierCV(base_svm, cv=3)

        logger.info(f"Initialized {model_type} classifier with params: {params}")

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> "SentimentClassifier":
        """Fit the model on training data.

        Args:
            X_train: TF-IDF feature matrix for training samples.
            y_train: Array of integer labels for training samples.

        Returns:
            self (for method chaining).
        """
        logger.info(f"Training {self.model_type} on {X_train.shape[0]} samples "
                     f"with {X_train.shape[1]} features...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info(f"{self.model_type} training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict sentiment labels for input features.

        Args:
            X: TF-IDF feature matrix for samples to classify.

        Returns:
            Array of predicted integer labels.

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if not self.is_trained:
            raise RuntimeError(f"{self.model_type} has not been trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for input features.

        Args:
            X: TF-IDF feature matrix.

        Returns:
            Array of shape (n_samples, n_classes) with probability estimates.
        """
        if not self.is_trained:
            raise RuntimeError(f"{self.model_type} has not been trained yet.")
        return self.model.predict_proba(X)

    def predict_with_labels(self, X: np.ndarray) -> list:
        """Predict and return human-readable label names with confidence scores.

        Args:
            X: TF-IDF feature matrix.

        Returns:
            List of dictionaries with 'label' and 'confidence' keys.
        """
        predictions = self.predict(X)
        probabilities = self.predict_proba(X)

        results = []
        for pred, probs in zip(predictions, probabilities):
            results.append({
                "label": LABEL_NAMES.get(pred, str(pred)),
                "confidence": float(np.max(probs)),
                "probabilities": {
                    LABEL_NAMES[i]: float(p) for i, p in enumerate(probs)
                },
            })
        return results

    def save(self, path: str):
        """Save the trained model to disk.

        Args:
            path: File path for the saved model (.joblib extension recommended).
        """
        if not self.is_trained:
            logger.warning("Saving an untrained model.")
        joblib.dump({"model": self.model, "model_type": self.model_type}, path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "SentimentClassifier":
        """Load a previously saved model from disk.

        Args:
            path: File path to the saved model.

        Returns:
            SentimentClassifier instance with loaded model.
        """
        data = joblib.load(path)
        instance = cls.__new__(cls)
        instance.model = data["model"]
        instance.model_type = data["model_type"]
        instance.is_trained = True
        logger.info(f"Model loaded from {path} (type: {instance.model_type})")
        return instance


def build_all_classifiers(config: dict) -> Dict[str, SentimentClassifier]:
    """Build all three classical classifiers from configuration.

    Args:
        config: Full configuration dictionary with 'classical_models' section.

    Returns:
        Dictionary mapping model names to SentimentClassifier instances.
    """
    models_cfg = config["classical_models"]

    classifiers = {
        "naive_bayes": SentimentClassifier("naive_bayes", models_cfg.get("naive_bayes", {})),
        "logistic_regression": SentimentClassifier("logistic_regression", models_cfg.get("logistic_regression", {})),
        "svm": SentimentClassifier("svm", models_cfg.get("svm", {})),
    }

    logger.info(f"Built {len(classifiers)} classical classifiers.")
    return classifiers


def compare_classifiers(
    classifiers: Dict[str, SentimentClassifier],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """Train and evaluate all classifiers, returning accuracy scores.

    Args:
        classifiers: Dictionary of SentimentClassifier instances.
        X_train: Training feature matrix.
        y_train: Training labels.
        X_test: Test feature matrix.
        y_test: Test labels.

    Returns:
        Dictionary mapping model names to test accuracy scores.
    """
    from sklearn.metrics import accuracy_score

    results = {}
    for name, clf in classifiers.items():
        clf.train(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        logger.info(f"{name}: accuracy = {acc:.4f}")

    # Report best model
    best_model = max(results, key=results.get)
    logger.info(f"Best classical model: {best_model} (accuracy = {results[best_model]:.4f})")

    return results


if __name__ == "__main__":
    from data_loader import load_and_prepare
    from preprocessing import TextPreprocessor, TfidfFeatureExtractor

    # Load data
    X_train, X_test, y_train, y_test = load_and_prepare()

    # Preprocess
    preprocessor = TextPreprocessor()
    X_train_clean = preprocessor.preprocess_batch(X_train.tolist())
    X_test_clean = preprocessor.preprocess_batch(X_test.tolist())

    # Vectorize
    tfidf = TfidfFeatureExtractor(max_features=5000, ngram_range=(1, 2), min_df=1)
    X_train_tfidf = tfidf.fit_transform(X_train_clean)
    X_test_tfidf = tfidf.transform(X_test_clean)

    # Build and compare models
    from data_loader import load_config
    config = load_config()
    classifiers = build_all_classifiers(config)
    results = compare_classifiers(classifiers, X_train_tfidf, y_train, X_test_tfidf, y_test)

    print("\n=== Classical Model Comparison ===")
    for model_name, accuracy in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"  {model_name}: {accuracy:.4f}")
