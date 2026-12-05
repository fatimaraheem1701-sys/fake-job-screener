import pandas as pd
import streamlit as st

from src.data_prep import clean_data, load_data, split_data
from src.explain import format_reasons_for_ui, get_top_risk_reasons
from src.features import build_features, combine_text, extract_numeric_features
from src.model import evaluate_model, train_model

st.set_page_config(page_title="Fake Job Offer Screener", layout="wide")


@st.cache_resource
def setup_pipeline(csv_path: str = "data/fake_job_postings.csv"):
    df = load_data(csv_path)
    df_clean = clean_data(df, target_col="fraudulent")
    X_train, X_test, y_train, y_test = split_data(df_clean, target_col="fraudulent")

    X_train_feat, X_test_feat, feature_names, vectorizer, scaler = build_features(
        X_train, X_test
    )
    model = train_model(X_train_feat, y_train)
    metrics = evaluate_model(model, X_test_feat, y_test, threshold=0.5)

    return {
        "df_clean": df_clean,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_feat": X_train_feat,
        "X_test_feat": X_test_feat,
        "feature_names": feature_names,
        "vectorizer": vectorizer,
        "scaler": scaler,
        "model": model,
        "metrics": metrics,
    }


def score_single_ad(bundle: dict, title: str, company_name: str, company_profile: str, description: str):
    row_df = pd.DataFrame(
        [
            {
                "title": title,
                "company_name": company_name,
                "company_profile": company_profile,
                "description": description,
                "requirements": "",
                "benefits": "",
            }
        ]
    )

    num_raw = extract_numeric_features(row_df)
    num_scaled = bundle["scaler"].transform(num_raw)

    txt = combine_text(row_df)
    tfidf_vec = bundle["vectorizer"].transform(txt).toarray()

    import numpy as np
    feat_vec = np.hstack([num_scaled, tfidf_vec])[0]

    prob_fake = float(bundle["model"].predict_proba([feat_vec])[0, 1])
    reasons = get_top_risk_reasons(
        bundle["model"], feat_vec, bundle["feature_names"], top_k=5
    )
    formatted_reasons = format_reasons_for_ui(reasons)
    return prob_fake, formatted_reasons


st.title("Fake Job Offer Screener")
st.caption("Local Machine Learning Lab App — Built from scratch (TF-IDF + Tabular Risk Clues + Logistic Regression)")

try:
    bundle = setup_pipeline("data/fake_job_postings.csv")
except Exception as exc:
    st.error(f"Pipeline load karne mein masla aaya: {exc}")
    st.stop()

tab1, tab2 = st.tabs(["Screen a Job Ad", "Model Evaluation"])

with tab1:
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.subheader("Job Posting Details")
        sample_choice = st.selectbox(
            "Quick Sample Fill (Optional)",
            ["Custom Input", "Suspicious Ad Example", "Normal Ad Example"],
        )

        default_title = ""
        default_cname = ""
        default_cprof = ""
        default_desc = ""

        if sample_choice == "Suspicious Ad Example":
            default_title = "Urgent Remote Data Entry"
            default_cname = ""
            default_cprof = ""
            default_desc = "Earn $400 daily from home. Pay $30 registration fee on Telegram to start immediately."
        elif sample_choice == "Normal Ad Example":
            default_title = "Junior Python Developer"
            default_cname = "TechNova Solutions"
            default_cprof = "TechNova Solutions builds internal software tools and web applications."
            default_desc = "Looking for a junior Python developer familiar with Git, SQL, and basic data analysis."

        title = st.text_input("Job Title", value=default_title)
        company_name = st.text_input("Company Name", value=default_cname)
        company_profile = st.text_area("Company Profile", value=default_cprof, height=90)
        description = st.text_area("Job Description", value=default_desc, height=150)

        threshold = st.slider("Risk Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
        check_btn = st.button("Analyze Job Ad", type="primary")

    with col_right:
        st.subheader("Screening Result")
        if check_btn:
            if not (title.strip() or description.strip()):
                st.warning("Kam az kam Job Title ya Job Description likhein.")
            else:
                prob_fake, reasons = score_single_ad(
                    bundle, title, company_name, company_profile, description
                )
                is_high_risk = prob_fake >= threshold
                st.metric("Estimated Scam Probability", f"{prob_fake * 100:.1f}%")

                if is_high_risk:
                    st.error("Verdict: High Risk / Likely Fake")
                else:
                    st.success("Verdict: Lower Risk / Likely Real")

                st.markdown("**Top Risk Signals:**")
                for item in reasons:
                    st.write(f"- {item}")

with tab2:
    metrics = bundle["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Clean Rows", f"{len(bundle['df_clean']):,}")
    c2.metric("Test ROC-AUC", f"{metrics['roc_auc']:.3f}")
    c3.metric("Best F1 Score", f"{metrics['best_f1']:.3f} (@ {metrics['best_threshold']:.2f})")

    st.markdown("**Classification Report (Threshold = 0.50)**")
    st.code(metrics["classification_report"], language="text")

    st.markdown("**Confusion Matrix (Rows = Actual [0=Real, 1=Fake], Cols = Predicted)**")
    cm_df = pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual Real (0)", "Actual Fake (1)"],
        columns=["Pred Real (0)", "Pred Fake (1)"],
    )
    st.dataframe(cm_df, use_container_width=True)