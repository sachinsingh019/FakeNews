import pandas as pd
from typing import List, Tuple
from sklearn.model_selection import train_test_split

def load_dataset(path: str, text_cols: List[str], label_col: str, valid_size: float = 0.2, random_state: int = 42):
    df = pd.read_csv(path)
    df = df.dropna(subset=text_cols + [label_col])
    # Combine text columns
    df["text_joined"] = df[text_cols].astype(str).agg(" ".join, axis=1)
    X = df["text_joined"].values
    y = df[label_col].values
    X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=valid_size, random_state=random_state, stratify=y)
    return (X_train, y_train), (X_valid, y_valid)

def load_inference_df(path: str, text_cols: List[str], label_col: str = None):
    df = pd.read_csv(path)
    df = df.dropna(subset=text_cols)
    df["text_joined"] = df[text_cols].astype(str).agg(" ".join, axis=1)
    return df
