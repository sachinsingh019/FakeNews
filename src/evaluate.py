import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, precision_recall_curve, average_precision_score
from .data import load_dataset
from .utils import load_sklearn

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--test_path", required=True)
    ap.add_argument("--text_cols", nargs="+", required=True)
    ap.add_argument("--label_col", required=True)
    args = ap.parse_args()

    (X_train, y_train), (X_valid, y_valid) = load_dataset(args.test_path, args.text_cols, args.label_col)
    X = np.concatenate([X_train, X_valid])
    y = np.concatenate([y_train, y_valid])

    model, vectorizer, meta = load_sklearn(args.model_dir)
    X_t = vectorizer.transform(X)
    preds = model.predict(X_t)
    probs = model.predict_proba(X_t)[:,1]

    print(classification_report(y, preds, digits=3))

    cm = confusion_matrix(y, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title("Confusion Matrix (Baseline)")
    plt.savefig(f"{args.model_dir}/confusion_matrix.png", bbox_inches="tight")
    print(f"Saved confusion matrix to {args.model_dir}/confusion_matrix.png")

    precision, recall, _ = precision_recall_curve(y, probs)
    ap = average_precision_score(y, probs)
    plt.figure()
    plt.step(recall, precision, where="post")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"PR Curve (AP={ap:.3f})")
    plt.savefig(f"{args.model_dir}/pr_curve.png", bbox_inches="tight")
    print(f"Saved PR curve to {args.model_dir}/pr_curve.png")

if __name__ == "__main__":
    main()
