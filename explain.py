import numpy as np
from sklearn.linear_model import LogisticRegression


def get_top_risk_reasons(
    model: LogisticRegression,
    feature_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """
    Kisi ek sample (1D feature vector) ke liye top positive (fake-leaning)
    reasons aur unka contribution score return karta hai.
    """
    weights = model.coef_[0]
    row_1d = np.asarray(feature_row).ravel()
    contributions = row_1d * weights

    # Sirf positive contributions (jo fake/scam ki taraf ishara karein)
    positive_indices = np.where(contributions > 0)[0]
    if len(positive_indices) == 0:
        return []

    sorted_idx = positive_indices[np.argsort(contributions[positive_indices])[::-1]]
    top_idx = sorted_idx[:top_k]

    reasons = []
    for idx in top_idx:
        name = feature_names[idx]
        # Display ko thora saaf banayein
        clean_name = name.replace("tfidf_", "phrase/word: ")
        reasons.append((clean_name, float(contributions[idx])))

    return reasons


def format_reasons_for_ui(reasons: list[tuple[str, float]]) -> list[str]:
    if not reasons:
        return ["No strong scam indicators stood out in the text or company fields."]
    lines = []
    for label, score in reasons:
        lines.append(f"{label} (risk impact: +{score:.3f})")
    return lines