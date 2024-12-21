"""
Unit tests for the classical ML models module.

Tests cover model initialization, training, prediction, serialization,
and the multi-model comparison workflow.
"""

import pytest
import numpy as np
from scipy.sparse import csr_matrix
import sys
import os

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from classical_model import SentimentClassifier, build_all_classifiers, LABEL_NAMES


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def sample_tfidf_data():
    """Create synthetic TF-IDF feature data for testing.

    Returns sparse matrices simulating TF-IDF output with 3 classes.
    """
    np.random.seed(42)
    n_train, n_test, n_features = 60, 15, 50

    # Generate features with some class-specific signal
    X_train = np.random.rand(n_train, n_features)
    X_test = np.random.rand(n_test, n_features)

    # Create labels with 3 balanced classes
    y_train = np.array([0] * 20 + [1] * 20 + [2] * 20)
    y_test = np.array([0] * 5 + [1] * 5 + [2] * 5)

    # Add some signal: class 0 has higher values in first features, etc.
    for i in range(20):
        X_train[i, :10] += 1.0  # class 0
        X_train[20 + i, 15:25] += 1.0  # class 1
        X_train[40 + i, 30:40] += 1.0  # class 2
    for i in range(5):
        X_test[i, :10] += 1.0
        X_test[5 + i, 15:25] += 1.0
        X_test[10 + i, 30:40] += 1.0

    return (
        csr_matrix(X_train),
        csr_matrix(X_test),
        y_train,
        y_test,
    )


@pytest.fixture
def sample_config():
    """Create a sample configuration dictionary."""
    return {
        "classical_models": {
            "naive_bayes": {"alpha": 1.0},
            "logistic_regression": {"C": 1.0, "max_iter": 1000, "solver": "lbfgs"},
            "svm": {"C": 1.0, "max_iter": 5000},
        }
    }


# ============================================================
# SentimentClassifier Initialization Tests
# ============================================================

class TestClassifierInit:
    """Tests for SentimentClassifier initialization."""

    def test_init_naive_bayes(self):
        """Test Naive Bayes classifier initialization."""
        clf = SentimentClassifier("naive_bayes", {"alpha": 1.0})
        assert clf.model_type == "naive_bayes"
        assert clf.is_trained is False

    def test_init_logistic_regression(self):
        """Test Logistic Regression classifier initialization."""
        clf = SentimentClassifier("logistic_regression", {"C": 1.0, "max_iter": 500})
        assert clf.model_type == "logistic_regression"
        assert clf.is_trained is False

    def test_init_svm(self):
        """Test SVM classifier initialization."""
        clf = SentimentClassifier("svm", {"C": 1.0})
        assert clf.model_type == "svm"
        assert clf.is_trained is False

    def test_init_invalid_model(self):
        """Test that invalid model type raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported model type"):
            SentimentClassifier("random_forest")

    def test_init_default_params(self):
        """Test initialization with default parameters."""
        clf = SentimentClassifier("logistic_regression")
        assert clf.model_type == "logistic_regression"

    def test_init_none_params(self):
        """Test initialization with None params uses defaults."""
        clf = SentimentClassifier("naive_bayes", None)
        assert clf.model_type == "naive_bayes"


# ============================================================
# Training Tests
# ============================================================

class TestClassifierTraining:
    """Tests for model training."""

    @pytest.mark.parametrize("model_type", ["naive_bayes", "logistic_regression", "svm"])
    def test_train_sets_is_trained(self, model_type, sample_tfidf_data):
        """Test that training sets the is_trained flag."""
        X_train, _, y_train, _ = sample_tfidf_data
        clf = SentimentClassifier(model_type)
        clf.train(X_train, y_train)
        assert clf.is_trained is True

    @pytest.mark.parametrize("model_type", ["naive_bayes", "logistic_regression", "svm"])
    def test_train_returns_self(self, model_type, sample_tfidf_data):
        """Test that train returns self for method chaining."""
        X_train, _, y_train, _ = sample_tfidf_data
        clf = SentimentClassifier(model_type)
        result = clf.train(X_train, y_train)
        assert result is clf


# ============================================================
# Prediction Tests
# ============================================================

class TestClassifierPrediction:
    """Tests for model prediction."""

    @pytest.mark.parametrize("model_type", ["naive_bayes", "logistic_regression", "svm"])
    def test_predict_shape(self, model_type, sample_tfidf_data):
        """Test that predictions have correct shape."""
        X_train, X_test, y_train, y_test = sample_tfidf_data
        clf = SentimentClassifier(model_type)
        clf.train(X_train, y_train)
        preds = clf.predict(X_test)
        assert preds.shape == y_test.shape

    @pytest.mark.parametrize("model_type", ["naive_bayes", "logistic_regression", "svm"])
    def test_predict_valid_labels(self, model_type, sample_tfidf_data):
        """Test that predictions contain only valid label values."""
        X_train, X_test, y_train, _ = sample_tfidf_data
        clf = SentimentClassifier(model_type)
        clf.train(X_train, y_train)
        preds = clf.predict(X_test)
        assert set(preds).issubset({0, 1, 2})

    @pytest.mark.parametrize("model_type", ["naive_bayes", "logistic_regression", "svm"])
    def test_predict_proba_shape(self, model_type, sample_tfidf_data):
        """Test that probability predictions have correct shape."""
        X_train, X_test, y_train, _ = sample_tfidf_data
        clf = SentimentClassifier(model_type)
        clf.train(X_train, y_train)
        proba = clf.predict_proba(X_test)
        assert proba.shape == (X_test.shape[0], 3)

    @pytest.mark.parametrize("model_type", ["naive_bayes", "logistic_regression", "svm"])
    def test_predict_proba_sums_to_one(self, model_type, sample_tfidf_data):
        """Test that probability predictions sum to approximately 1."""
        X_train, X_test, y_train, _ = sample_tfidf_data
        clf = SentimentClassifier(model_type)
        clf.train(X_train, y_train)
        proba = clf.predict_proba(X_test)
        row_sums = proba.sum(axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(X_test.shape[0]), decimal=5)

    def test_predict_before_train_raises(self, sample_tfidf_data):
        """Test that prediction before training raises RuntimeError."""
        _, X_test, _, _ = sample_tfidf_data
        clf = SentimentClassifier("logistic_regression")
        with pytest.raises(RuntimeError, match="not been trained"):
            clf.predict(X_test)

    def test_predict_proba_before_train_raises(self, sample_tfidf_data):
        """Test that probability prediction before training raises RuntimeError."""
        _, X_test, _, _ = sample_tfidf_data
        clf = SentimentClassifier("logistic_regression")
        with pytest.raises(RuntimeError, match="not been trained"):
            clf.predict_proba(X_test)

    @pytest.mark.parametrize("model_type", ["naive_bayes", "logistic_regression", "svm"])
    def test_predict_with_labels(self, model_type, sample_tfidf_data):
        """Test predict_with_labels returns proper format."""
        X_train, X_test, y_train, _ = sample_tfidf_data
        clf = SentimentClassifier(model_type)
        clf.train(X_train, y_train)
        results = clf.predict_with_labels(X_test)

        assert len(results) == X_test.shape[0]
        for result in results:
            assert "label" in result
            assert "confidence" in result
            assert "probabilities" in result
            assert result["label"] in LABEL_NAMES.values()
            assert 0.0 <= result["confidence"] <= 1.0


# ============================================================
# Serialization Tests
# ============================================================

class TestClassifierSerialization:
    """Tests for model save/load functionality."""

    @pytest.mark.parametrize("model_type", ["naive_bayes", "logistic_regression", "svm"])
    def test_save_and_load(self, model_type, sample_tfidf_data, tmp_path):
        """Test that a trained model can be saved and loaded."""
        X_train, X_test, y_train, _ = sample_tfidf_data

        # Train and save
        clf = SentimentClassifier(model_type)
        clf.train(X_train, y_train)
        original_preds = clf.predict(X_test)

        save_path = str(tmp_path / f"{model_type}.joblib")
        clf.save(save_path)

        # Load and compare
        loaded_clf = SentimentClassifier.load(save_path)
        loaded_preds = loaded_clf.predict(X_test)

        np.testing.assert_array_equal(original_preds, loaded_preds)
        assert loaded_clf.model_type == model_type
        assert loaded_clf.is_trained is True


# ============================================================
# Multi-Model Comparison Tests
# ============================================================

class TestBuildAllClassifiers:
    """Tests for the build_all_classifiers helper."""

    def test_builds_three_classifiers(self, sample_config):
        """Test that all three classifier types are built."""
        classifiers = build_all_classifiers(sample_config)
        assert len(classifiers) == 3
        assert "naive_bayes" in classifiers
        assert "logistic_regression" in classifiers
        assert "svm" in classifiers

    def test_all_classifiers_untrained(self, sample_config):
        """Test that built classifiers are initially untrained."""
        classifiers = build_all_classifiers(sample_config)
        for name, clf in classifiers.items():
            assert clf.is_trained is False

    @pytest.mark.parametrize("model_type", ["naive_bayes", "logistic_regression", "svm"])
    def test_classifier_achieves_reasonable_accuracy(self, model_type, sample_tfidf_data):
        """Test that trained classifiers achieve above-random accuracy on structured data."""
        X_train, X_test, y_train, y_test = sample_tfidf_data
        clf = SentimentClassifier(model_type)
        clf.train(X_train, y_train)
        preds = clf.predict(X_test)
        accuracy = np.mean(preds == y_test)
        # With the signal we added, accuracy should be above random (33%)
        assert accuracy > 0.33, f"{model_type} accuracy ({accuracy:.2f}) not above random chance"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
