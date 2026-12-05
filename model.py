import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def train_model(X_train_feat: np.ndarray, y_train) -> LogisticRegression:
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train_feat, y_train)
    return model


def evaluate_model(model: LogisticRegression, X_test_feat: np.ndarray, y_test, threshold: float = 0.5):
    # Fake (class 1) hone ki probability (0.0 se 1.0 ke darmiyan)
    probs = model.predict_proba(X_test_feat)[:, 1]
    preds = (probs >= threshold).astype(int)

    auc = roc_auc_score(y_test, probs)
    cm = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, target_names=["Real (0)", "Fake (1)"], digits=3)

    # Best F1 threshold nikalne ke liye precision-recall curve
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    f1_scores = np.where(
        (precisions[:-1] + recalls[:-1]) > 0,
        2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1]),
        0.0,
    )
    best_idx = int(np.argmax(f1_scores)) if len(f1_scores) > 0 else 0
    best_threshold = float(thresholds[best_idx]) if len(thresholds) > 0 else threshold
    best_f1 = float(f1_scores[best_idx]) if len(f1_scores) > 0 else 0.0

    return {
        "probs": probs,
        "preds": preds,
        "roc_auc": float(auc),
        "confusion_matrix": cm,
        "classification_report": report,
        "best_threshold": best_threshold,
        "best_f1": best_f1,
    }