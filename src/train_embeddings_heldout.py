import os
from itertools import product

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sentence_transformers import SentenceTransformer

df = pd.read_csv("data/text_records.csv")

benign_ids = sorted(df[df["label"] == 0]["template_id"].unique())
mal_ids = sorted(df[df["label"] == 1]["template_id"].unique())

model = SentenceTransformer("all-MiniLM-L6-v2")
all_emb = model.encode(df["text"].tolist(), show_progress_bar=False)

records = []
for b, m in product(benign_ids, mal_ids):
    test_mask = df["template_id"].isin([b, m])
    train_idx, test_idx = df[~test_mask].index, df[test_mask].index
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(all_emb[train_idx], df.loc[train_idx, "label"])
    pred = clf.predict(all_emb[test_idx])
    records.append({
        "held_out_benign": b, "held_out_malicious": m,
        "accuracy": accuracy_score(df.loc[test_idx, "label"], pred),
        "precision": precision_score(df.loc[test_idx, "label"], pred, zero_division=0),
        "recall": recall_score(df.loc[test_idx, "label"], pred, zero_division=0),
        "f1": f1_score(df.loc[test_idx, "label"], pred, zero_division=0),
    })

all_runs = pd.DataFrame(records)
os.makedirs("results", exist_ok=True)
all_runs.to_csv("results/embeddings_heldout_runs.csv", index=False)

summary = all_runs[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"]).round(3)
summary.to_csv("results/embeddings_heldout_summary.csv")
print(summary)
print("Total splits:", len(benign_ids) * len(mal_ids))