import argparse
import streamlit as st
import joblib
import os
import numpy as np

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

def load_sklearn(model_dir):
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    vectorizer = joblib.load(os.path.join(model_dir, "vectorizer.joblib"))
    meta = {}
    try:
        import json
        with open(os.path.join(model_dir, "meta.json")) as f:
            meta = json.load(f)
    except Exception:
        meta = {"type": "tfidf_lr"}
    return model, vectorizer, meta

def predict_and_explain(model, vectorizer, text, top_k=10):
    X = vectorizer.transform([text])
    prob = float(model.predict_proba(X)[0,1])
    pred = int(prob >= 0.5)
    # Explanation: top positive/negative tokens by weight present in the text
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = model.coef_[0]
    idx = X.nonzero()[1]
    contribs = coefs[idx]
    tokens = feature_names[idx]
    order = np.argsort(contribs)
    top_neg = [(tokens[i], contribs[i]) for i in order[:top_k]]
    top_pos = [(tokens[i], contribs[i]) for i in order[-top_k:][::-1]]
    return pred, prob, top_pos, top_neg

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="models/tfidf_lr")
    parser.add_argument("--text_cols", nargs="+", default=["title","text"])
    args, _ = parser.parse_known_args()

    st.title("📰 Fake News Detector")
    st.write("Enter a headline or article text to classify it as likely **Fake (1)** or **Real (0)**. This demo uses a TF‑IDF + Logistic Regression model.")

    model, vectorizer, meta = load_sklearn(args.model_dir)

    col1, col2 = st.columns(2)
    with col1:
        title = st.text_input("Title (optional)", "")
    with col2:
        source = st.text_input("Source/Author (ignored by model)", "")

    text = st.text_area("Article Text", height=200, value="")
    if st.button("Classify"):
        joined = (title + " " + text).strip()
        if not joined:
            st.warning("Please enter some text.")
        else:
            pred, prob, top_pos, top_neg = predict_and_explain(model, vectorizer, joined)
            st.subheader("Prediction")
            st.metric("Label (1=fake, 0=real)", pred)
            st.metric("Confidence (prob of fake)", f"{prob:.3f}")

            st.subheader("Top tokens pushing to FAKE (positive weight)")
            for tok, w in top_pos:
                st.write(f"- {tok}: {w:.4f}")

            st.subheader("Top tokens pushing to REAL (negative weight)")
            for tok, w in top_neg:
                st.write(f"- {tok}: {w:.4f}")

    st.caption("Model: TF‑IDF + Logistic Regression. For a stronger model, fine‑tune DistilBERT with src/train_bert.py and adapt the app.")

if __name__ == "__main__":
    main()
