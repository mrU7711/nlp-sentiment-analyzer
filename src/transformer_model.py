"""
Transformer-based sentiment classification using DistilBERT.

Implements fine-tuning of the DistilBERT model for multi-class sentiment
analysis using the HuggingFace Transformers library with a custom
training pipeline built on the Trainer API.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Sentiment label mapping
ID_TO_LABEL = {0: "negative", 1: "neutral", 2: "positive"}
LABEL_TO_ID = {v: k for k, v in ID_TO_LABEL.items()}


class SentimentDataset(Dataset):
    """PyTorch Dataset for sentiment analysis with transformer tokenization.

    Tokenizes text samples using DistilBERT tokenizer and stores them
    as tensors ready for model input.

    Attributes:
        encodings: Tokenized and encoded text representations.
        labels: Tensor of integer labels.
    """

    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 256):
        """Initialize the dataset with text and labels.

        Args:
            texts: List of raw text strings.
            labels: List of integer sentiment labels.
            tokenizer: HuggingFace tokenizer instance.
            max_length: Maximum sequence length for tokenization.
        """
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def compute_metrics(eval_pred) -> Dict[str, float]:
    """Compute evaluation metrics for the Trainer callback.

    Calculates accuracy, weighted F1, precision, and recall scores
    used during training evaluation.

    Args:
        eval_pred: EvalPrediction object with predictions and label_ids.

    Returns:
        Dictionary of metric names to float values.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_weighted": f1_score(labels, predictions, average="weighted", zero_division=0),
        "precision_weighted": precision_score(labels, predictions, average="weighted", zero_division=0),
        "recall_weighted": recall_score(labels, predictions, average="weighted", zero_division=0),
    }


class TransformerSentimentModel:
    """DistilBERT-based sentiment classifier with fine-tuning support.

    Wraps the HuggingFace DistilBertForSequenceClassification model
    with convenience methods for training, evaluation, and inference.

    Attributes:
        model_name: Name of the pretrained model (default: 'distilbert-base-uncased').
        num_labels: Number of output classes.
        tokenizer: DistilBERT tokenizer instance.
        model: DistilBERT classification model.
        device: Torch device (CPU or CUDA).
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 3,
        max_length: int = 256,
    ):
        """Initialize the transformer model and tokenizer.

        Args:
            model_name: HuggingFace model identifier.
            num_labels: Number of sentiment classes.
            max_length: Maximum token sequence length.
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        logger.info(f"Loading tokenizer: {model_name}")
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)

        logger.info(f"Loading model: {model_name} with {num_labels} labels")
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=ID_TO_LABEL,
            label2id=LABEL_TO_ID,
        )
        self.model.to(self.device)
        logger.info(f"Model loaded on device: {self.device}")

    def create_dataset(self, texts: List[str], labels: List[int]) -> SentimentDataset:
        """Create a SentimentDataset from texts and labels.

        Args:
            texts: List of raw review texts.
            labels: List of integer labels.

        Returns:
            SentimentDataset ready for the Trainer.
        """
        return SentimentDataset(texts, labels, self.tokenizer, self.max_length)

    def get_training_args(self, config: dict) -> TrainingArguments:
        """Build TrainingArguments from configuration dictionary.

        Args:
            config: Dictionary with transformer training parameters.

        Returns:
            HuggingFace TrainingArguments object.
        """
        transformer_cfg = config["transformer"]

        return TrainingArguments(
            output_dir=transformer_cfg.get("output_dir", "models/distilbert-sentiment"),
            num_train_epochs=transformer_cfg.get("num_epochs", 3),
            per_device_train_batch_size=transformer_cfg.get("batch_size", 16),
            per_device_eval_batch_size=transformer_cfg.get("batch_size", 16),
            learning_rate=transformer_cfg.get("learning_rate", 2e-5),
            warmup_steps=transformer_cfg.get("warmup_steps", 100),
            weight_decay=transformer_cfg.get("weight_decay", 0.01),
            logging_steps=transformer_cfg.get("logging_steps", 50),
            eval_strategy=transformer_cfg.get("eval_strategy", "epoch"),
            save_strategy=transformer_cfg.get("save_strategy", "epoch"),
            load_best_model_at_end=transformer_cfg.get("load_best_model_at_end", True),
            metric_for_best_model=transformer_cfg.get("metric_for_best_model", "f1_weighted"),
            greater_is_better=True,
            save_total_limit=2,
            report_to="none",
            fp16=torch.cuda.is_available(),
        )

    def build_trainer(
        self,
        train_dataset: SentimentDataset,
        eval_dataset: SentimentDataset,
        training_args: TrainingArguments,
    ) -> Trainer:
        """Build a HuggingFace Trainer with early stopping.

        Args:
            train_dataset: Training dataset.
            eval_dataset: Evaluation dataset.
            training_args: Training arguments configuration.

        Returns:
            Configured Trainer instance.
        """
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )
        return trainer

    def train(
        self,
        train_texts: List[str],
        train_labels: List[int],
        eval_texts: List[str],
        eval_labels: List[int],
        config: dict,
    ) -> Dict[str, float]:
        """Fine-tune the DistilBERT model on sentiment data.

        Args:
            train_texts: Training review texts.
            train_labels: Training integer labels.
            eval_texts: Evaluation review texts.
            eval_labels: Evaluation integer labels.
            config: Full configuration dictionary.

        Returns:
            Dictionary of training metrics.
        """
        logger.info("Preparing datasets for transformer training...")
        train_dataset = self.create_dataset(train_texts, train_labels)
        eval_dataset = self.create_dataset(eval_texts, eval_labels)

        training_args = self.get_training_args(config)
        trainer = self.build_trainer(train_dataset, eval_dataset, training_args)

        logger.info("Starting DistilBERT fine-tuning...")
        train_result = trainer.train()

        # Log training metrics
        metrics = train_result.metrics
        logger.info(f"Training complete. Metrics: {metrics}")

        return metrics

    def predict(self, texts: List[str]) -> List[Dict[str, any]]:
        """Run inference on new texts and return predictions with probabilities.

        Args:
            texts: List of review texts to classify.

        Returns:
            List of prediction dictionaries with 'label', 'confidence', and 'probabilities'.
        """
        self.model.eval()

        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**encodings)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)

        results = []
        for probs in probabilities:
            pred_id = torch.argmax(probs).item()
            results.append({
                "label": ID_TO_LABEL[pred_id],
                "confidence": probs[pred_id].item(),
                "probabilities": {
                    ID_TO_LABEL[i]: probs[i].item() for i in range(self.num_labels)
                },
            })

        return results

    def save_model(self, output_dir: str):
        """Save the fine-tuned model and tokenizer to disk.

        Args:
            output_dir: Directory to save model files.
        """
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Model and tokenizer saved to {output_dir}")

    @classmethod
    def load_model(cls, model_dir: str, num_labels: int = 3) -> "TransformerSentimentModel":
        """Load a fine-tuned model from disk.

        Args:
            model_dir: Directory containing the saved model.
            num_labels: Number of sentiment classes.

        Returns:
            TransformerSentimentModel with loaded weights.
        """
        instance = cls.__new__(cls)
        instance.num_labels = num_labels
        instance.max_length = 256
        instance.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        instance.tokenizer = DistilBertTokenizerFast.from_pretrained(model_dir)
        instance.model = DistilBertForSequenceClassification.from_pretrained(model_dir)
        instance.model.to(instance.device)

        logger.info(f"Model loaded from {model_dir}")
        return instance


if __name__ == "__main__":
    # Demonstrate model initialization (no training without GPU)
    print("Initializing DistilBERT sentiment model...")
    model = TransformerSentimentModel(
        model_name="distilbert-base-uncased",
        num_labels=3,
        max_length=256,
    )
    print(f"Model device: {model.device}")
    print(f"Model parameters: {sum(p.numel() for p in model.model.parameters()):,}")

    # Quick inference demo
    sample_texts = [
        "This product is absolutely incredible, best purchase ever!",
        "Terrible quality, it broke on the first day.",
        "It works fine, nothing special really.",
    ]
    print("\nRunning inference on sample texts...")
    results = model.predict(sample_texts)
    for text, result in zip(sample_texts, results):
        print(f"\n  Text: {text}")
        print(f"  Prediction: {result['label']} (confidence: {result['confidence']:.4f})")
