# Fake News Detection (NLP, Intermediate)

An end-to-end NLP project that detects fake/real news from article text and titles.
It includes:
- **Baseline**: TF‑IDF + Logistic Regression
- **Advanced**: DistilBERT fine-tuning with Hugging Face `transformers`
- **Evaluation**: precision, recall, F1; confusion matrix; calibration curve
- **Deployment**: Streamlit app for interactive predictions and model explainability for the baseline

## Dataset
Use the Kaggle "Fake News" dataset (train.csv with columns like `title`, `text`, `label`).
Place files as:
```
data/train.csv
data/test.csv   # optional (or split from train.csv)
```

## Quickstart
```bash
# 1) Create venv and install deps
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) Train baseline TF-IDF model
python -m src.train_tfidf --train_path data/train.csv --text_cols title text --label_col label --model_dir models/tfidf_lr

# 3) Evaluate baseline
python -m src.evaluate --model_dir models/tfidf_lr --test_path data/train.csv --text_cols title text --label_col label

# 4) (Optional) Fine‑tune DistilBERT
python -m src.train_bert --train_path data/train.csv --text_cols title text --label_col label --model_dir models/distilbert

# 5) Run Streamlit app
streamlit run app/streamlit_app.py -- --model_dir models/tfidf_lr --text_cols title text
```

## Project Structure
```
nlp-fake-news/
├─ app/
│  └─ streamlit_app.py
├─ data/
│  └─ (put train.csv here)
├─ models/
│  └─ (trained models saved here)
├─ notebooks/
│  └─ (optional exploration)
├─ src/
│  ├─ data.py
│  ├─ utils.py
│  ├─ train_tfidf.py
│  ├─ train_bert.py
│  └─ evaluate.py
└─ requirements.txt
```

## Notes
- For the baseline, explanations are shown using linear model coefficients on top tokens.
- For BERT, explanations in the app are confidence-only by default to keep it lightweight.
