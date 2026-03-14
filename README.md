# Government Tech Assessment: Fake Job Posting Detection

This repository contains my submission for a government technology / data science assessment.  
The project focuses on **detecting fraudulent (fake/scam) job postings** using machine learning and exploratory data analysis (EDA).

## Project Overview

Online job boards are increasingly targeted by scammers who post fake listings to steal personal information, money, or trick applicants.  
This work analyzes patterns in real vs. fake job postings and builds a classification pipeline to identify scams with high recall while keeping false positives reasonable.

**Dataset**:  
- [Real / Fake Job Posting Prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction) (Kaggle)  
- ~18,000 job postings with a binary `fraudulent` label (0 = real, 1 = fake)  
- Features include text fields (title, description, company profile, requirements, benefits), employment type, location, etc.

**Goals**:
- Understand key differences between legitimate and fraudulent postings (missing data, language patterns, keywords, industries, etc.)
- Build effective features and a composite scoring system
- Train and evaluate a classification model handling class imbalance

## Repository Contents

- `GDP-GASP-BAIT.ipynb`  
  Main Jupyter Notebook containing:
  - Full EDA (missing value analysis by label, word clouds, scam keyword detection, industry/employment_type fraud rates)
  - Feature engineering (scam keyword counts, missing indicators, red flag composite score)
  - Correlation analysis
  - Model training & evaluation (with class weights for imbalance)

- `X_train_final.npz` / `X_test_final.npz`  
  Preprocessed feature matrices (sparse or dense NumPy arrays)

- `y_train.npy` / `y_test.npy`  
  Corresponding binary labels (0 = legitimate, 1 = fraudulent)

- `feature_names.json`  
  List of engineered + original feature names

- `class_weights.json`  
  Class weights used to handle severe imbalance (~95% legitimate vs ~5% fraudulent)

## Key Insights from EDA

- **Missing company_profile** is the strongest single signal (~68% missing in fraud vs ~16% in legit)
- Scam keywords ("work from home", "earn", "no experience", "urgent") appear 5–10× more in fraudulent posts
- High-risk categories: Oil & Energy (~38% fraud), Accounting (~36%), Part-time jobs (~9%)
- Composite **Red Flag Score** (0–8) catches ~68% of frauds at ≥4 threshold with ~15% false positive rate
- Fraudulent posts use vague buzzwords ("customer", "data", "position", "solution") and lack concrete details

## Modeling Approach (in notebook)

1. Text preprocessing + TF-IDF / count vectorization
2. Engineered binary/missing indicators + keyword counts
3. Composite rule-based score as a strong baseline
4. Evaluation: Focus on recall for fraud class + precision/recall/F1/ROC-AUC

## How to Reproduce

1. Download the dataset from Kaggle: [link](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
2. Place `fake_job_postings.csv` (or similar) in the repo root
3. Run `GDP-GASP-BAIT.ipynb` step-by-step (requires pandas, numpy, scikit-learn, matplotlib/seaborn, wordcloud, etc.)
4. Preprocessing outputs are saved as `.npz`/`.npy`/`.json` for modeling

## Technologies Used

- Python 3
- Jupyter Notebook
- pandas, numpy, scikit-learn
- matplotlib, seaborn, wordcloud
- (Optional: LightGBM / XGBoost for modeling)

## Future Improvements

- Advanced NLP: BERT embeddings or sentence transformers
- Anomaly detection for zero-shot cases
- Deployment: Simple web app / API for real-time scoring
- Active learning loop for ongoing moderation
