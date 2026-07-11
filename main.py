"""
main.py
-------
Entry point. Loads data, preprocesses it, trains LogisticRegressionCustom,
compares thresholds, evaluates on the test set, and saves all required
output files.

Example run:
    python main.py --data data/student_risk_sample.csv --target at_risk --epochs 2000 --lr 0.01 --threshold auto
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no GUI needed, just save the figure
import matplotlib.pyplot as plt

from preprocessing import prepare_dataset, manual_train_val_test_split, ManualStandardScaler
from logistic_regression import LogisticRegressionCustom
from metrics import evaluate_all, f1_score as compute_f1


def parse_args():
    parser = argparse.ArgumentParser(description="Custom Logistic Regression - Student At-Risk Prediction")
    parser.add_argument("--data", type=str, required=True, help="Path to input CSV file")
    parser.add_argument("--target", type=str, default="at_risk", help="Target column name")
    parser.add_argument("--epochs", type=int, default=2000, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.01, help="Learning rate")
    parser.add_argument("--threshold", type=str, default="auto",
                         help="'auto' to select best threshold by validation F1, or a fixed float like 0.5")
    parser.add_argument("--outdir", type=str, default="outputs", help="Directory to save outputs")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Load + preprocess
    # ---------------------------------------------------------
    X, y, ids, feature_cols, df = prepare_dataset(args.data, target_column=args.target)

    print("Dataset loaded successfully")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print(f"Target column: {args.target}")
    print("Input features:")
    print(", ".join(feature_cols))
    print()

    # ---------------------------------------------------------
    # 2. Manual train/val/test split
    # ---------------------------------------------------------
    (X_train, y_train, ids_train,
     X_val, y_val, ids_val,
     X_test, y_test, ids_test) = manual_train_val_test_split(X, y, ids)

    print(f"Train size: {len(X_train)}")
    print(f"Validation size: {len(X_val)}")
    print(f"Test size: {len(X_test)}")
    print()

    # ---------------------------------------------------------
    # 3. Manual feature scaling (fit on train only, avoids leakage)
    # ---------------------------------------------------------
    scaler = ManualStandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # ---------------------------------------------------------
    # 4. Train model
    # ---------------------------------------------------------
    print("Training started...")
    model = LogisticRegressionCustom(learning_rate=args.lr, epochs=args.epochs, verbose=True, print_every=max(1, args.epochs // 4))
    model.fit(X_train_scaled, y_train)
    print()

    print("Final learned weights and bias:")
    for name, w in zip(feature_cols, model.weights):
        print(f"  {name}: {w:.4f}")
    print(f"  bias: {model.bias:.4f}")
    print()

    # ---------------------------------------------------------
    # 5. Threshold comparison on validation data
    # ---------------------------------------------------------
    val_proba = model.predict_proba(X_val_scaled)
    thresholds_to_test = [0.3, 0.5, 0.7]

    print("Threshold comparison on validation data:")
    print("Threshold Accuracy Precision Recall F1")
    threshold_rows = []
    best_threshold = thresholds_to_test[0]
    best_f1 = -1.0
    for t in thresholds_to_test:
        val_pred = (val_proba >= t).astype(int)
        m = evaluate_all(y_val, val_pred, val_proba)
        print(f"{t:.2f}      {m['accuracy']:.2f}     {m['precision']:.2f}      {m['recall']:.2f}   {m['f1_score']:.2f}")
        threshold_rows.append({
            "threshold": t,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
        })
        if m["f1_score"] > best_f1:
            best_f1 = m["f1_score"]
            best_threshold = t

    if args.threshold != "auto":
        best_threshold = float(args.threshold)

    print()
    print(f"Best threshold selected: {best_threshold:.2f}")
    print()

    # ---------------------------------------------------------
    # 6. Final evaluation on test set
    # ---------------------------------------------------------
    test_proba = model.predict_proba(X_test_scaled)
    test_pred = (test_proba >= best_threshold).astype(int)
    test_metrics = evaluate_all(y_test, test_pred, test_proba)
    cm = test_metrics["confusion_matrix"]

    print("Final test results:")
    print(f"TP: {cm['TP']} | TN: {cm['TN']} | FP: {cm['FP']} | FN: {cm['FN']}")
    print(f"Accuracy: {test_metrics['accuracy']:.2f}")
    print(f"Precision: {test_metrics['precision']:.2f}")
    print(f"Recall: {test_metrics['recall']:.2f}")
    print(f"F1 Score: {test_metrics['f1_score']:.2f}")
    print(f"Log Loss: {test_metrics['log_loss']:.2f}")
    print()

    # ---------------------------------------------------------
    # 7. Save outputs
    # ---------------------------------------------------------
    predictions_path = os.path.join(args.outdir, "predictions.csv")
    metrics_path = os.path.join(args.outdir, "metrics.json")
    threshold_path = os.path.join(args.outdir, "threshold_comparison.csv")
    loss_curve_path = os.path.join(args.outdir, "loss_curve.png")

    pred_df = pd.DataFrame({
        "student_id": ids_test,
        "actual_label": y_test.astype(int),
        "predicted_probability": test_proba.round(4),
        "predicted_label": test_pred,
        "threshold": best_threshold,
    })
    pred_df.to_csv(predictions_path, index=False)

    metrics_out = {
        "accuracy": round(test_metrics["accuracy"], 4),
        "precision": round(test_metrics["precision"], 4),
        "recall": round(test_metrics["recall"], 4),
        "f1_score": round(test_metrics["f1_score"], 4),
        "log_loss": round(test_metrics["log_loss"], 4),
        "threshold": best_threshold,
        "confusion_matrix": cm,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics_out, f, indent=2)

    pd.DataFrame(threshold_rows).to_csv(threshold_path, index=False)

    plt.figure(figsize=(8, 5))
    plt.plot(model.loss_history, color="#1f77b4")
    plt.title("Training Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Binary Cross Entropy Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(loss_curve_path)
    plt.close()

    # -----------------------------------------------------
    # 8. Extra visualizations (all matplotlib, all optional
    #    but useful for understanding/report screenshots)
    # -----------------------------------------------------

    # 8a. Confusion matrix heatmap
    confusion_matrix_path = os.path.join(args.outdir, "confusion_matrix.png")
    cm_grid = np.array([[cm["TN"], cm["FP"]],
                         [cm["FN"], cm["TP"]]])
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm_grid, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted: Not At Risk", "Predicted: At Risk"])
    ax.set_yticklabels(["Actual: Not At Risk", "Actual: At Risk"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm_grid[i, j], ha="center", va="center",
                     color="white" if cm_grid[i, j] > cm_grid.max() / 2 else "black",
                     fontsize=16, fontweight="bold")
    ax.set_title(f"Confusion Matrix (threshold={best_threshold:.2f})")
    plt.tight_layout()
    plt.savefig(confusion_matrix_path)
    plt.close()

    # 8b. Threshold comparison bar chart
    threshold_chart_path = os.path.join(args.outdir, "threshold_comparison.png")
    t_df = pd.DataFrame(threshold_rows)
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score"]
    x = np.arange(len(t_df))
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, metric in enumerate(metrics_to_plot):
        ax.bar(x + i * width, t_df[metric], width, label=metric)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels([f"{t:.1f}" for t in t_df["threshold"]])
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold Comparison on Validation Data")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(threshold_chart_path)
    plt.close()

    # 8c. Feature importance (learned weight magnitude, since features are
    #     standardized this is a fair comparison of relative influence)
    feature_importance_path = os.path.join(args.outdir, "feature_importance.png")
    order = np.argsort(np.abs(model.weights))
    sorted_features = [feature_cols[i] for i in order]
    sorted_weights = model.weights[order]
    colors = ["#d62728" if w > 0 else "#2ca02c" for w in sorted_weights]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(sorted_features, sorted_weights, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Learned Weight (standardized features)")
    ax.set_title("Feature Importance\n(red = increases at-risk probability, green = decreases it)")
    plt.tight_layout()
    plt.savefig(feature_importance_path)
    plt.close()

    print(f"Predictions saved to {predictions_path}")
    print(f"Metrics saved to {metrics_path}")
    print(f"Threshold comparison saved to {threshold_path}")
    print(f"Loss curve saved to {loss_curve_path}")
    print(f"Confusion matrix chart saved to {confusion_matrix_path}")
    print(f"Threshold comparison chart saved to {threshold_chart_path}")
    print(f"Feature importance chart saved to {feature_importance_path}")


if __name__ == "__main__":
    main()
