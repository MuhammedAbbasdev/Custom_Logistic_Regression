# """
# metrics.py
# ----------
# All evaluation metrics implemented from scratch (no sklearn.metrics).
# """

import numpy as np


def confusion_matrix(y_true, y_pred):
    """
    Returns TP, TN, FP, FN counts.
    Positive class = 1 (At Risk), Negative class = 0 (Not At Risk).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}


def accuracy_score(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    total = cm["TP"] + cm["TN"] + cm["FP"] + cm["FN"]
    if total == 0:
        return 0.0
    return (cm["TP"] + cm["TN"]) / total


def precision_score(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    denom = cm["TP"] + cm["FP"]
    if denom == 0:
        return 0.0
    return cm["TP"] / denom


def recall_score(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    denom = cm["TP"] + cm["FN"]
    if denom == 0:
        return 0.0
    return cm["TP"] / denom


def f1_score(y_true, y_pred):
    p = precision_score(y_true, y_pred)
    r = recall_score(y_true, y_pred)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def log_loss(y_true, y_proba, epsilon=1e-15):
    """
    Binary Cross Entropy computed on predicted probabilities
    (same formula used inside training, applied here for evaluation).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_proba = np.clip(np.asarray(y_proba, dtype=float), epsilon, 1 - epsilon)
    m = y_true.shape[0]
    loss = -(1 / m) * np.sum(
        y_true * np.log(y_proba) + (1 - y_true) * np.log(1 - y_proba)
    )
    return loss


def evaluate_all(y_true, y_pred, y_proba):
    """Convenience wrapper returning every metric in one dict."""
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
        "log_loss": log_loss(y_true, y_proba),
        "confusion_matrix": cm,
    }
