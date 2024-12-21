# NLP Sentiment Analyzer

A sentiment analysis engine for product reviews that compares classical machine learning approaches (TF-IDF + Naive Bayes / Logistic Regression / SVM) with a fine-tuned transformer model (DistilBERT). Built as a Master 1 NLP project.

## Overview

This project implements a complete NLP pipeline for three-class sentiment classification (positive, neutral, negative) on product review data. It provides two complementary approaches:

1. **Classical ML Pipeline**: Text preprocessing with NLTK (tokenization, stopword removal, lemmatization), TF-IDF feature extraction, and three classifiers (Multinomial Naive Bayes, Logistic Regression, Linear SVM).
2. **Transformer Pipeline**: Fine-tuning DistilBERT from HuggingFace for sequence classification with the Trainer API.

## Project Structure

```
nlp-sentiment-analyzer/
├── config/
│   └── config.yaml              # Model parameters, data paths, hyperparameters
├── data/
│   └── sample_reviews.csv       # 30 sample product reviews with labels
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Dataset loading, text cleaning, train/test split
│   ├── preprocessing.py         # Tokenization, TF-IDF vectorization, normalization
│   ├── classical_model.py       # Naive Bayes, Logistic Regression, SVM classifiers
│   ├── transformer_model.py     # DistilBERT fine-tuning with HuggingFace
│   ├── train.py                 # Training pipeline for both approaches
│   ├── evaluate.py              # Accuracy, F1 score, classification reports
│   └── predict.py               # Inference on new text inputs
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py    # Tests for preprocessing pipeline
│   └── test_models.py           # Tests for classical ML models
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

```bash
# Clone the repository
git clone https://github.com/mrU7711/nlp-sentiment-analyzer.git
cd nlp-sentiment-analyzer

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download NLTK data (done automatically on first import)
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

## Usage

### Training Classical Models

Train all three classical ML models (Naive Bayes, Logistic Regression, SVM) with TF-IDF features:

```bash
cd src
python train.py --approach classical --config ../config/config.yaml
```

### Training DistilBERT (Requires GPU)

Fine-tune the DistilBERT transformer model:

```bash
cd src
python train.py --approach transformer --config ../config/config.yaml
```

### Running Predictions

Predict sentiment for a single text:

```bash
cd src
python predict.py --model-type classical --text "This product is absolutely amazing!"
```

Interactive mode:

```bash
cd src
python predict.py --model-type classical --interactive
```

Batch prediction from file:

```bash
cd src
python predict.py --model-type classical --input-file reviews.txt --output-file results.csv
```

### Running Tests

```bash
pytest tests/ -v
```

## Preprocessing Pipeline

The text preprocessing pipeline (`src/preprocessing.py`) applies the following transformations:

1. **Lowercasing** - Normalize case to reduce vocabulary size
2. **Punctuation removal** - Strip punctuation characters
3. **Number removal** - Remove numeric tokens
4. **Tokenization** - Split text into tokens using NLTK `word_tokenize`
5. **Stopword removal** - Filter out English stopwords from NLTK corpus
6. **Lemmatization** - Reduce words to base forms using WordNet lemmatizer

TF-IDF vectorization then converts processed text into numerical features with configurable parameters (max features, n-gram range, document frequency thresholds).

## Models

### Classical ML

| Model               | Description                                      |
|---------------------|--------------------------------------------------|
| Multinomial NB      | Probabilistic classifier well-suited for text    |
| Logistic Regression | Linear model with multinomial cross-entropy loss |
| Linear SVM          | Maximum-margin classifier with linear kernel     |

All classifiers are trained on TF-IDF features with unigrams and bigrams.

### Transformer

DistilBERT (66M parameters) is fine-tuned using the HuggingFace `Trainer` API with:
- Learning rate: 2e-5 with linear warmup
- Weight decay: 0.01
- Early stopping with patience of 2 epochs
- FP16 mixed precision (when GPU is available)

## Configuration

All hyperparameters and paths are defined in `config/config.yaml`:

- **Data settings**: file paths, column names, test split ratio
- **Preprocessing**: TF-IDF parameters (max features, n-gram range, DF thresholds)
- **Classical models**: per-model hyperparameters (alpha, C, kernel, solver)
- **Transformer**: DistilBERT training configuration (epochs, batch size, learning rate)

## Evaluation Metrics

Models are evaluated using:
- **Accuracy**: Overall correct prediction rate
- **F1 Score** (weighted and macro): Harmonic mean of precision and recall
- **Precision / Recall**: Per-class and averaged
- **Confusion Matrix**: Detailed error analysis
- **Classification Report**: Full scikit-learn report with per-class breakdown

## Dependencies

- Python 3.9+
- transformers >= 4.35.0
- torch >= 2.1.0
- scikit-learn >= 1.3.0
- pandas, numpy, nltk
- pytest, pyyaml

See `requirements.txt` for the complete list.

## License

This project is for educational purposes (Master 1 NLP coursework).
