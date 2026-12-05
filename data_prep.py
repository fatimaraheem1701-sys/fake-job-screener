import pandas as pd
from sklearn.model_selection import train_test_split

TEXT_COLS = ["title", "company_profile", "description", "requirements", "benefits"]
META_COLS = ["employment_type", "required_experience", "required_education", "industry", "function"]


def load_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df


def clean_data(df: pd.DataFrame, target_col: str = "fraudulent") -> pd.DataFrame:
    df = df.copy()

    # Jahan fake (1) ya real (0) ka jawab hi khali ho, woh row hata do
    df = df.dropna(subset=[target_col])
    df[target_col] = df[target_col].astype(int)

    # Bilkul ek jaisi duplicate rows hata do
    df = df.drop_duplicates().reset_index(drop=True)

    # Text columns mein khali jagah (NaN) ko empty string "" bana do
    for col in TEXT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    # Extra detail columns mein khali jagah (NaN) ko "unknown" bana do
    for col in META_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("unknown").astype(str)

    return df


def split_data(
    df: pd.DataFrame,
    target_col: str = "fraudulent",
    test_size: float = 0.2,
    random_state: int = 42,
):
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test