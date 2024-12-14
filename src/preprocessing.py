"""
Text preprocessing module for the sentiment analysis pipeline.

Implements a full NLP preprocessing pipeline including tokenization,
stopword removal, lemmatization, and TF-IDF vectorization.
"""

import re
import string
import logging
from typing import List, Optional, Tuple

import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Download required NLTK resources (only once)
NLTK_RESOURCES = ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]


def download_nltk_data():
    """Download required NLTK data packages if not already present."""
    for resource in NLTK_RESOURCES:
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)
            logger.info(f"Downloaded NLTK resource: {resource}")


# Ensure NLTK data is available on module import
download_nltk_data()


class TextPreprocessor:
    """Full NLP text preprocessing pipeline.

    Applies the following transformations in order:
        1. Lowercasing
        2. Punctuation removal
        3. Tokenization
        4. Stopword removal
        5. Lemmatization

    Attributes:
        lowercase: Whether to convert text to lowercase.
        remove_punct: Whether to remove punctuation.
        remove_stops: Whether to remove stopwords.
        lemmatize: Whether to apply lemmatization.
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_punctuation: bool = True,
        remove_stopwords: bool = True,
        lemmatize: bool = True,
        custom_stopwords: Optional[List[str]] = None,
    ):
        self.lowercase = lowercase
        self.remove_punct = remove_punctuation
        self.remove_stops = remove_stopwords
        self.lemmatize_flag = lemmatize

        # Initialize stopwords set
        self._stop_words = set(stopwords.words("english"))
        if custom_stopwords:
            self._stop_words.update(custom_stopwords)

        # Initialize lemmatizer
        self._lemmatizer = WordNetLemmatizer()

        # Compile regex patterns for efficiency
        self._punct_pattern = re.compile(f"[{re.escape(string.punctuation)}]")
        self._number_pattern = re.compile(r"\d+")
        self._whitespace_pattern = re.compile(r"\s+")

    def _to_lowercase(self, text: str) -> str:
        """Convert text to lowercase."""
        return text.lower()

    def _remove_punctuation(self, text: str) -> str:
        """Remove all punctuation characters from text."""
        return self._punct_pattern.sub(" ", text)

    def _remove_numbers(self, text: str) -> str:
        """Replace numeric characters with empty string."""
        return self._number_pattern.sub("", text)

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text into individual words using NLTK word_tokenize."""
        return word_tokenize(text)

    def _remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove English stopwords from token list."""
        return [token for token in tokens if token not in self._stop_words]

    def _lemmatize(self, tokens: List[str]) -> List[str]:
        """Apply WordNet lemmatization to each token.

        Lemmatizes each token as both noun and verb, keeping the shorter
        result to capture the most reduced form.
        """
        lemmatized = []
        for token in tokens:
            # Try noun lemmatization
            noun_lemma = self._lemmatizer.lemmatize(token, pos="n")
            # Try verb lemmatization
            verb_lemma = self._lemmatizer.lemmatize(token, pos="v")
            # Keep the shorter form (more aggressively lemmatized)
            lemma = noun_lemma if len(noun_lemma) <= len(verb_lemma) else verb_lemma
            lemmatized.append(lemma)
        return lemmatized

    def preprocess(self, text: str) -> str:
        """Apply the full preprocessing pipeline to a single text string.

        Args:
            text: Raw input text.

        Returns:
            Preprocessed text as a single string with tokens joined by spaces.
        """
        if not isinstance(text, str) or len(text.strip()) == 0:
            return ""

        # Step 1: Lowercase
        if self.lowercase:
            text = self._to_lowercase(text)

        # Step 2: Remove punctuation
        if self.remove_punct:
            text = self._remove_punctuation(text)

        # Remove numbers
        text = self._remove_numbers(text)

        # Normalize whitespace
        text = self._whitespace_pattern.sub(" ", text).strip()

        # Step 3: Tokenize
        tokens = self._tokenize(text)

        # Filter out very short tokens
        tokens = [t for t in tokens if len(t) > 1]

        # Step 4: Remove stopwords
        if self.remove_stops:
            tokens = self._remove_stopwords(tokens)

        # Step 5: Lemmatize
        if self.lemmatize_flag:
            tokens = self._lemmatize(tokens)

        return " ".join(tokens)

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """Apply preprocessing to a batch of texts.

        Args:
            texts: List of raw text strings.

        Returns:
            List of preprocessed text strings.
        """
        processed = [self.preprocess(text) for text in texts]
        logger.info(f"Preprocessed {len(processed)} texts.")
        return processed


class TfidfFeatureExtractor:
    """TF-IDF feature extraction wrapper.

    Fits a TF-IDF vectorizer on training data and transforms both
    training and test data into sparse feature matrices.

    Attributes:
        max_features: Maximum number of TF-IDF features.
        ngram_range: Tuple specifying n-gram range (e.g., (1, 2) for unigrams+bigrams).
        min_df: Minimum document frequency for a term to be included.
        max_df: Maximum document frequency for a term to be included.
    """

    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 2,
        max_df: float = 0.95,
    ):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self._is_fitted = False

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit the TF-IDF vectorizer and transform training texts.

        Args:
            texts: List of preprocessed training texts.

        Returns:
            Sparse TF-IDF feature matrix for training data.
        """
        features = self.vectorizer.fit_transform(texts)
        self._is_fitted = True
        logger.info(f"TF-IDF fitted: vocabulary size = {len(self.vectorizer.vocabulary_)}, "
                     f"feature matrix shape = {features.shape}")
        return features

    def transform(self, texts: List[str]) -> np.ndarray:
        """Transform new texts using the already-fitted vectorizer.

        Args:
            texts: List of preprocessed texts to transform.

        Returns:
            Sparse TF-IDF feature matrix.

        Raises:
            RuntimeError: If the vectorizer has not been fitted yet.
        """
        if not self._is_fitted:
            raise RuntimeError("TF-IDF vectorizer has not been fitted. Call fit_transform first.")
        features = self.vectorizer.transform(texts)
        logger.info(f"TF-IDF transformed: {features.shape[0]} samples")
        return features

    def get_feature_names(self) -> List[str]:
        """Return the list of feature names (vocabulary terms)."""
        if not self._is_fitted:
            raise RuntimeError("TF-IDF vectorizer has not been fitted yet.")
        return self.vectorizer.get_feature_names_out().tolist()

    def save(self, path: str):
        """Save the fitted vectorizer to disk."""
        joblib.dump(self.vectorizer, path)
        logger.info(f"TF-IDF vectorizer saved to {path}")

    def load(self, path: str):
        """Load a previously fitted vectorizer from disk."""
        self.vectorizer = joblib.load(path)
        self._is_fitted = True
        logger.info(f"TF-IDF vectorizer loaded from {path}")


def build_preprocessing_pipeline(config: dict) -> Tuple[TextPreprocessor, TfidfFeatureExtractor]:
    """Build preprocessing components from configuration dictionary.

    Args:
        config: Dictionary with 'preprocessing' section from config.yaml.

    Returns:
        Tuple of (TextPreprocessor, TfidfFeatureExtractor).
    """
    prep_cfg = config["preprocessing"]

    preprocessor = TextPreprocessor(
        lowercase=prep_cfg.get("lowercase", True),
        remove_punctuation=prep_cfg.get("remove_punctuation", True),
        remove_stopwords=prep_cfg.get("remove_stopwords", True),
        lemmatize=prep_cfg.get("lemmatize", True),
    )

    tfidf_extractor = TfidfFeatureExtractor(
        max_features=prep_cfg.get("max_tfidf_features", 10000),
        ngram_range=tuple(prep_cfg.get("ngram_range", [1, 2])),
        min_df=prep_cfg.get("min_df", 2),
        max_df=prep_cfg.get("max_df", 0.95),
    )

    return preprocessor, tfidf_extractor


if __name__ == "__main__":
    # Quick demonstration of the preprocessing pipeline
    sample_texts = [
        "This product is AMAZING! I absolutely love it. Best purchase ever!!!",
        "Terrible quality, broke after 2 days. Don't buy this garbage.",
        "It's okay I guess. Nothing special but works fine for the price.",
    ]

    preprocessor = TextPreprocessor()
    for text in sample_texts:
        processed = preprocessor.preprocess(text)
        print(f"Original:    {text}")
        print(f"Processed:   {processed}")
        print()
