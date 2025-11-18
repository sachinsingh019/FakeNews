import argparse, os
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.model_selection import train_test_split
import pandas as pd
from .utils import ensure_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_path", required=True)
    ap.add_argument("--text_cols", nargs="+", required=True)
    ap.add_argument("--label_col", required=True)
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--model_name", default="distilbert-base-uncased")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    args = ap.parse_args()

    df = pd.read_csv(args.train_path).dropna(subset=args.text_cols + [args.label_col])
    df["text_joined"] = df[args.text_cols].astype(str).agg(" ".join, axis=1)
    train_df, valid_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[args.label_col])

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(batch):
        return tokenizer(batch["text_joined"], truncation=True, padding="max_length", max_length=256)

    train_ds = Dataset.from_pandas(train_df[["text_joined", args.label_col]].rename(columns={args.label_col:"label"}))
    valid_ds = Dataset.from_pandas(valid_df[["text_joined", args.label_col]].rename(columns={args.label_col:"label"}))

    train_ds = train_ds.map(tokenize, batched=True)
    valid_ds = valid_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir=args.model_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to=[]
    )

    def compute_metrics(eval_pred):
        from sklearn.metrics import precision_recall_fscore_support, accuracy_score
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
        acc = accuracy_score(labels, preds)
        return {"accuracy": acc, "f1": f1, "precision": precision, "recall": recall}

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    trainer.train()
    ensure_dir(args.model_dir)
    trainer.save_model(args.model_dir)
    tokenizer.save_pretrained(args.model_dir)
    print(f"Saved fine-tuned model to {args.model_dir}")

if __name__ == "__main__":
    main()
