import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

SUSPICIOUS_WORDS = [
    "fee", "fees", "deposit", "wire", "telegram", "whatsapp",
    "urgent", "urgently", "immediate", "earn", "daily", "weekly",
    "registration", "training", "kit", "crypto", "gift card"
]


def combine_text(df: pd.DataFrame) -> pd.Series:
    cols = ["title", "company_profile", "description", "requirements", "benefits"]
    present = [c for c in cols if c in df.columns]
    if not present:
        return pd.Series([""] * len(df), index=df.index)
    combined = df[present[0]].astype(str)
    for c in present[1:]:
        combined = combined + " " + df[c].astype(str)
    return combined.str.lower().str.strip()


def extract_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)

    text = combine_text(df)
    feats["char_len"] = text.str.len()
    feats["word_count"] = text.str.split().str.len()

    if "company_profile" in df.columns:
        comp = df["company_profile"].astype(str).str.strip()
        feats["missing_company_profile"] = (comp == "").astype(int)
        feats["company_profile_len"] = comp.str.len()
    else:
        feats["missing_company_profile"] = 1
        feats["company_profile_len"] = 0

    if "company_name" in df.columns:
        cname = df["company_name"].astype(str).str.strip()
        feats["missing_company_name"] = (cname == "").astype(int)
    else:
        feats["missing_company_name"] = 1

    # Suspicious words count (word boundary se taake galat match kam ho)
    pattern = r"\b(" + "|".join(re.escape(w) for w in SUSPICIOUS_WORDS) + r")\b"
    feats["suspicious_word_count"] = text.str.count(pattern)

    return feats


def build_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    # 1. Numeric clues (fit sirf Train par, transform Train aur Test dono par)
    num_train_raw = extract_numeric_features(X_train)
    num_test_raw = extract_numeric_features(X_test)

    scaler = StandardScaler()
    num_train = scaler.fit_transform(num_train_raw)
    num_test = scaler.transform(num_test_raw)

    # 2. Text TF-IDF (fit sirf Train par, transform Train aur Test dono par)
    txt_train = combine_text(X_train)
    txt_test = combine_text(X_test)

    vectorizer = TfidfVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        stop_words="english"
    )
    tfidf_train = vectorizer.fit_transform(txt_train).toarray()
    tfidf_test = vectorizer.transform(txt_test).toarray()

    # Dono number sets ko side-by-side jor dein
    X_train_feat = np.hstack([num_train, tfidf_train])
    X_test_feat = np.hstack([num_test, tfidf_test])

    feature_names = list(num_train_raw.columns) + [
        f"tfidf_{w}" for w in vectorizer.get_feature_names_out()
    ]

    return X_train_feat, X_test_feat, feature_names, vectorizer, scaler