# Fake Job Offer Screener

A from-scratch machine learning application to flag potentially fraudulent job postings and explain key risk indicators without relying on external APIs or pretrained language models.

## Overview
- **Dataset:** EMSCAD (`fake_job_postings.csv`) with 17,880 cleaned records (17,014 real vs. 866 fake), split via stratified train/test splitting.
- **Features:** Tabular completeness & risk cues (`missing_company_profile`, `missing_company_name`, text length, suspicious keyword counts) combined with word and bigram TF-IDF features (`ngram_range=(1, 2)`).
- **Model:** `LogisticRegression` with `class_weight="balanced"` to account for class imbalance, evaluated using ROC-AUC, precision, recall, F1-score, and confusion matrix.
- **Explainability:** Feature-level contribution scoring (`value * weight`) highlighting top positive risk signals for individual postings.

## Project Structure
- `src/data_prep.py` — Data loading, cleaning, and stratified split
- `src/features.py` — Numeric risk features, scaling, and TF-IDF feature construction
- `src/model.py` — Model training, thresholded predictions, and evaluation metrics
- `src/explain.py` — Top scam risk reason extraction and UI formatting
- `app.py` — Interactive Streamlit app for job ad screening and model evaluation

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
