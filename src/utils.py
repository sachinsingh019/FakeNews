import os, json, joblib
from typing import Any

def save_json(obj: Any, path: str):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def load_json(path: str):
    with open(path) as f:
        return json.load(f)

def ensure_dir(d: str):
    os.makedirs(d, exist_ok=True)

def save_sklearn(model, vectorizer, model_dir: str, meta: dict):
    ensure_dir(model_dir)
    joblib.dump(model, os.path.join(model_dir, "model.joblib"))
    joblib.dump(vectorizer, os.path.join(model_dir, "vectorizer.joblib"))
    save_json(meta, os.path.join(model_dir, "meta.json"))

def load_sklearn(model_dir: str):
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    vectorizer = joblib.load(os.path.join(model_dir, "vectorizer.joblib"))
    meta = load_json(os.path.join(model_dir, "meta.json"))
    return model, vectorizer, meta
