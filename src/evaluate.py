"""
Evaluation module for the sentiment analysis pipeline.

Provides functions to compute classification metrics, generate
detailed evaluation reports, and compare model performances.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

LABEL_NAMES = ["negative", "neutral", "positive"]


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "model",
    label_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Compute comprehensive classification metrics.

    Calculates accuracy, weighted and macro-averaged F1 score,
    precision, and recall for the given predictions.

    Args:
        y_true: Ground truth integer labels.
        y_pred: Predicted integer labels.
        model_name: Name of the model (for logging).
        label_names: Optional list of class names for the report.

    Returns:
        Dictionary of metric names to float values.
    """
    if label_names is None:
        label_names = LABEL_NAMES

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }

    logger.info(f"[{model_name}] Accuracy: {metrics['accuracy']:.4f} | "
                f"F1 (weighted): {metrics['f1_weighted']:.4f} | "
                f"F1 (macro): {metrics['f1_macro']:.4f}")

    return metrics


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: Optional[List[str]] = None,
    output_dict: bool = False,
) -> str:
    """Generate a detailed scikit-learn classification report.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        label_names: Names of the classes.
        output_dict: If True, return as dictionary instead of string.

    Returns:
        Classification report as formatted string or dictionary.
    """
    if label_names is None:
        label_names = LABEL_NAMES

    return classification_report(
        y_true, y_pred,
        target_names=label_names,
        zero_division=0,
        output_dict=output_dict,
    )


def get_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> np.ndarray:
    """Compute the confusion matrix.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Confusion matrix as a numpy array of shape (n_classes, n_classes).
    """
    return confusion_matrix(y_true, y_pred)


def format_confusion_matrix(
    cm: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> str:
    """Format confusion matrix as a readable string.

    Args:
        cm: Confusion matrix array.
        label_names: Class names for row/column headers.

    Returns:
        Formatted string representation of the confusion matrix.
    """
    if label_names is None:
        label_names = LABEL_NAMES

    # Header
    header = f"{'':>12}" + "".join(f"{name:>12}" for name in label_names)
    lines = [header, "-" * len(header)]

    # Rows
    for i, name in enumerate(label_names):
        row_values = "".join(f"{cm[i, j]:>12}" for j in range(len(label_names)))
        lines.append(f"{name:>12}{row_values}")

    return "\n".join(lines)


def per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Compute per-class precision, recall, and F1 scores.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        label_names: Class names.

    Returns:
        Nested dictionary: {class_name: {metric_name: value}}.
    """
    if label_names is None:
        label_names = LABEL_NAMES

    report_dict = classification_report(
        y_true, y_pred,
        target_names=label_names,
        zero_division=0,
        output_dict=True,
    )

    per_class = {}
    for label in label_names:
        if label in report_dict:
            per_class[label] = {
                "precision": report_dict[label]["precision"],
                "recall": report_dict[label]["recall"],
                "f1_score": report_dict[label]["f1-score"],
                "support": int(report_dict[label]["support"]),
            }

    return per_class


def generate_report(
    model_name: str,
    metrics: Dict[str, float],
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None,
) -> str:
    """Generate a comprehensive evaluation report for a model.

    Args:
        model_name: Name of the evaluated model.
        metrics: Dictionary of computed metrics.
        y_true: Optional ground truth labels for detailed report.
        y_pred: Optional predictions for detailed report.

    Returns:
        Formatted report string.
    """
    lines = [
        "",
        "=" * 60,
        f"  EVALUATION REPORT: {model_name.upper()}",
        "=" * 60,
        "",
        "  Overall Metrics:",
        f"    Accuracy:            {metrics['accuracy']:.4f}",
        f"    F1 (weighted):       {metrics['f1_weighted']:.4f}",
        f"    F1 (macro):          {metrics['f1_macro']:.4f}",
        f"    Precision (weighted): {metrics['precision_weighted']:.4f}",
        f"    Recall (weighted):   {metrics['recall_weighted']:.4f}",
    ]

    if y_true is not None and y_pred is not None:
        lines.append("")
        lines.append("  Classification Report:")
        report = get_classification_report(y_true, y_pred)
        for line in report.split("\n"):
            lines.append(f"    {line}")

        lines.append("")
        lines.append("  Confusion Matrix:")
        cm = get_confusion_matrix(y_true, y_pred)
        cm_str = format_confusion_matrix(cm)
        for line in cm_str.split("\n"):
            lines.append(f"    {line}")

    lines.append("")
    lines.append("=" * 60)

    report_str = "\n".join(lines)
    return report_str


def compare_models(
    model_results: Dict[str, Dict[str, float]],
) -> str:
    """Generate a comparison table across multiple models.

    Args:
        model_results: Dictionary mapping model names to their metrics dictionaries.

    Returns:
        Formatted comparison table string.
    """
    lines = [
        "",
        "=" * 80,
        "  MODEL COMPARISON",
        "=" * 80,
        "",
        f"  {'Model':<25} {'Accuracy':>10} {'F1 (W)':>10} {'F1 (M)':>10} {'Prec (W)':>10} {'Rec (W)':>10}",
        "  " + "-" * 75,
    ]

    # Sort by weighted F1 score
    sorted_models = sorted(model_results.items(), key=lambda x: x[1]["f1_weighted"], reverse=True)

    for name, metrics in sorted_models:
        lines.append(
            f"  {name:<25} "
            f"{metrics['accuracy']:>10.4f} "
            f"{metrics['f1_weighted']:>10.4f} "
            f"{metrics['f1_macro']:>10.4f} "
            f"{metrics['precision_weighted']:>10.4f} "
            f"{metrics['recall_weighted']:>10.4f}"
        )

    lines.append("  " + "-" * 75)
    best_name = sorted_models[0][0]
    lines.append(f"\n  Winner: {best_name} (F1 weighted = {sorted_models[0][1]['f1_weighted']:.4f})")
    lines.append("")
    lines.append("=" * 80)

    return "\n".join(lines)


if __name__ == "__main__":
    # Quick demonstration with dummy data
    np.random.seed(42)
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 2])
    y_pred = np.array([0, 1, 2, 0, 0, 2, 1, 1, 2, 1])

    metrics = evaluate_model(y_true, y_pred, model_name="demo")
    report = generate_report("Demo Model", metrics, y_true, y_pred)
    print(report)
