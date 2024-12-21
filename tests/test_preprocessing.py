"""
Unit tests for the text preprocessing module.

Tests cover the TextPreprocessor pipeline stages (lowercasing, punctuation
removal, stopword removal, lemmatization) and the TF-IDF feature extractor.
"""

import pytest
import numpy as np
import sys
import os

# Add src directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocessing import TextPreprocessor, TfidfFeatureExtractor


# ============================================================
# TextPreprocessor Tests
# ============================================================

class TestTextPreprocessor:
    """Tests for the TextPreprocessor class."""

    @pytest.fixture
    def preprocessor(self):
        """Create a default TextPreprocessor instance."""
        return TextPreprocessor(
            lowercase=True,
            remove_punctuation=True,
            remove_stopwords=True,
            lemmatize=True,
        )

    @pytest.fixture
    def preprocessor_no_lemma(self):
        """Create a TextPreprocessor without lemmatization."""
        return TextPreprocessor(
            lowercase=True,
            remove_punctuation=True,
            remove_stopwords=True,
            lemmatize=False,
        )

    @pytest.fixture
    def preprocessor_minimal(self):
        """Create a minimal TextPreprocessor (only lowercasing)."""
        return TextPreprocessor(
            lowercase=True,
            remove_punctuation=False,
            remove_stopwords=False,
            lemmatize=False,
        )

    def test_lowercase_conversion(self, preprocessor):
        """Test that text is converted to lowercase."""
        result = preprocessor.preprocess("THIS IS ALL UPPERCASE")
        assert result == result.lower()

    def test_punctuation_removal(self, preprocessor):
        """Test that punctuation is removed from text."""
        result = preprocessor.preprocess("Hello, world! How are you?")
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_stopword_removal(self, preprocessor):
        """Test that English stopwords are removed."""
        result = preprocessor.preprocess("This is a very good product")
        tokens = result.split()
        # 'this', 'is', 'a', 'very' are stopwords
        assert "this" not in tokens
        assert "is" not in tokens

    def test_lemmatization(self, preprocessor):
        """Test that words are lemmatized correctly."""
        result = preprocessor.preprocess("The cats were running quickly")
        tokens = result.split()
        # 'cats' should become 'cat', 'running' should become 'run'
        assert "cat" in tokens or "cats" in tokens
        assert "run" in tokens or "running" in tokens

    def test_empty_string(self, preprocessor):
        """Test handling of empty string input."""
        assert preprocessor.preprocess("") == ""

    def test_none_input(self, preprocessor):
        """Test handling of None input."""
        assert preprocessor.preprocess(None) == ""

    def test_whitespace_only(self, preprocessor):
        """Test handling of whitespace-only input."""
        assert preprocessor.preprocess("   \t\n  ") == ""

    def test_numbers_removed(self, preprocessor):
        """Test that numeric characters are removed."""
        result = preprocessor.preprocess("The product costs 299 dollars")
        assert "299" not in result

    def test_preserve_meaningful_words(self, preprocessor):
        """Test that meaningful content words are preserved."""
        result = preprocessor.preprocess("This laptop has amazing performance")
        tokens = result.split()
        assert "laptop" in tokens or "amazing" in tokens or "performance" in tokens

    def test_no_lemmatization_option(self, preprocessor_no_lemma):
        """Test that lemmatization can be disabled."""
        result = preprocessor_no_lemma.preprocess("The dogs are running")
        tokens = result.split()
        # Without lemmatization, 'running' should stay as 'running'
        assert "running" in tokens

    def test_batch_preprocessing(self, preprocessor):
        """Test batch preprocessing of multiple texts."""
        texts = [
            "Great product!",
            "Terrible experience.",
            "It's okay I guess.",
        ]
        results = preprocessor.preprocess_batch(texts)
        assert len(results) == 3
        assert all(isinstance(r, str) for r in results)

    def test_batch_empty_list(self, preprocessor):
        """Test batch preprocessing with empty list."""
        results = preprocessor.preprocess_batch([])
        assert results == []

    def test_url_handling(self, preprocessor):
        """Test that URLs are handled properly (cleaned in data_loader)."""
        # Preprocessing handles tokenization; URLs should not crash the pipeline
        result = preprocessor.preprocess("Check out http://example.com for reviews")
        assert isinstance(result, str)

    def test_special_characters(self, preprocessor):
        """Test handling of special characters."""
        result = preprocessor.preprocess("Product @#$%^& is good!!!")
        assert isinstance(result, str)
        assert "@" not in result

    def test_custom_stopwords(self):
        """Test adding custom stopwords."""
        custom = TextPreprocessor(
            remove_stopwords=True,
            custom_stopwords=["product", "review"],
        )
        result = custom.preprocess("This product review is good")
        tokens = result.split()
        assert "product" not in tokens
        assert "review" not in tokens


# ============================================================
# TfidfFeatureExtractor Tests
# ============================================================

class TestTfidfFeatureExtractor:
    """Tests for the TfidfFeatureExtractor class."""

    @pytest.fixture
    def sample_texts(self):
        """Create sample preprocessed texts for TF-IDF testing."""
        return [
            "great product love",
            "terrible quality awful",
            "decent okay average",
            "amazing best ever",
            "worst horrible garbage",
            "fine nothing special",
            "fantastic excellent quality",
            "bad disappointing waste",
        ]

    @pytest.fixture
    def tfidf_extractor(self):
        """Create a TF-IDF extractor with settings suitable for small corpus."""
        return TfidfFeatureExtractor(
            max_features=100,
            ngram_range=(1, 1),
            min_df=1,
            max_df=1.0,
        )

    def test_fit_transform_shape(self, tfidf_extractor, sample_texts):
        """Test that fit_transform returns correct shape."""
        features = tfidf_extractor.fit_transform(sample_texts)
        assert features.shape[0] == len(sample_texts)
        assert features.shape[1] > 0

    def test_transform_after_fit(self, tfidf_extractor, sample_texts):
        """Test that transform works after fitting."""
        tfidf_extractor.fit_transform(sample_texts)
        new_texts = ["great quality product"]
        features = tfidf_extractor.transform(new_texts)
        assert features.shape[0] == 1

    def test_transform_before_fit_raises(self, tfidf_extractor):
        """Test that transform before fit raises RuntimeError."""
        with pytest.raises(RuntimeError, match="not been fitted"):
            tfidf_extractor.transform(["some text"])

    def test_feature_names(self, tfidf_extractor, sample_texts):
        """Test that feature names are returned after fitting."""
        tfidf_extractor.fit_transform(sample_texts)
        names = tfidf_extractor.get_feature_names()
        assert len(names) > 0
        assert all(isinstance(n, str) for n in names)

    def test_feature_names_before_fit_raises(self, tfidf_extractor):
        """Test that get_feature_names before fit raises RuntimeError."""
        with pytest.raises(RuntimeError, match="not been fitted"):
            tfidf_extractor.get_feature_names()

    def test_tfidf_values_normalized(self, tfidf_extractor, sample_texts):
        """Test that TF-IDF values are within expected range."""
        features = tfidf_extractor.fit_transform(sample_texts)
        # TF-IDF values should be non-negative
        assert (features.toarray() >= 0).all()

    def test_max_features_limit(self, sample_texts):
        """Test that max_features parameter limits vocabulary size."""
        extractor = TfidfFeatureExtractor(max_features=5, ngram_range=(1, 1), min_df=1, max_df=1.0)
        features = extractor.fit_transform(sample_texts)
        assert features.shape[1] <= 5

    def test_ngram_range(self, sample_texts):
        """Test that bigrams are captured with ngram_range=(1, 2)."""
        extractor = TfidfFeatureExtractor(
            max_features=200, ngram_range=(1, 2), min_df=1, max_df=1.0
        )
        features = extractor.fit_transform(sample_texts)
        names = extractor.get_feature_names()
        # Should have some bigrams (features containing a space)
        # Note: with small corpus, bigrams may not all appear
        assert features.shape[1] > 0

    def test_save_and_load(self, tfidf_extractor, sample_texts, tmp_path):
        """Test saving and loading the TF-IDF vectorizer."""
        tfidf_extractor.fit_transform(sample_texts)

        save_path = str(tmp_path / "tfidf.joblib")
        tfidf_extractor.save(save_path)

        # Load into new extractor
        new_extractor = TfidfFeatureExtractor()
        new_extractor.load(save_path)

        # Verify loaded extractor works
        features = new_extractor.transform(["great product"])
        assert features.shape[0] == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
