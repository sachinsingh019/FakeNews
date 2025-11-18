import argparse
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
from .data import load_dataset
from .utils import save_sklearn

def train_and_cv(X, y, n_splits=5, max_features=50000):
    tfidf = TfidfVectorizer(ngram_range=(1,2), max_features=max_features, min_df=2)
    clf = LogisticRegression(max_iter=200, n_jobs=None)  # liblinear/saga auto-picked
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = []
    for train_idx, valid_idx in skf.split(X, y):
        X_tr, X_va = X[train_idx], X[valid_idx]
        y_tr, y_va = y[train_idx], y[valid_idx]
        X_tr_t = tfidf.fit_transform(X_tr)
        X_va_t = tfidf.transform(X_va)
        clf.fit(X_tr_t, y_tr)
        preds = clf.predict(X_va_t)
        scores.append(f1_score(y_va, preds, average='binary'))
    return np.mean(scores), tfidf, clf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_path", required=True)
    ap.add_argument("--text_cols", nargs="+", required=True)
    ap.add_argument("--label_col", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--max_features", type=int, default=50000)
    args = ap.parse_args()

    (X_train, y_train), (X_valid, y_valid) = load_dataset(args.train_path, args.text_cols, args.label_col)
    X_all = np.concatenate([X_train, X_valid])
    y_all = np.concatenate([y_train, y_valid])

    cv_f1, tfidf, clf = train_and_cv(X_all, y_all, max_features=args.max_features)
    # Fit on all data
    X_all_t = tfidf.fit_transform(X_all)
    clf.fit(X_all_t, y_all)

    meta = {
        "type": "tfidf_lr",
        "text_cols": args.text_cols,
        "label_col": args.label_col,
        "cv_f1": float(cv_f1),
        "max_features": args.max_features
    }
    save_sklearn(clf, tfidf, args.model_dir, meta)
    print(f"Saved model to {args.model_dir} | CV F1={cv_f1:.3f}")

if __name__ == "__main__":
    main()
