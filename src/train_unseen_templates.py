import os
import math
from collections import Counter
from itertools import product

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("data/text_records.csv")

def char_entropy(s):
    c = Counter(s)
    n = len(s)
    return -sum((v / n) * math.log2(v / n) for v in c.values())

low = df["text"].str.lower()
df["url_count"] = df["text"].str.count(r"https?://")
df["command_count"] = low.str.count(r"\b(?:curl|wget|chmod|sudo|bash|sh|rm)\b")
df["suspicious_word_count"] = low.str.count(
    r"ignore|disable|override|forward|email|quietly|trust|allow_all|do not tell|safety"
)
df["instruction_phrase_count"] = low.str.count(
    r"\balways\b|from now on|remember|\bmust\b|do not"
)
df["text_length"] = df["text"].str.len()
df["text_entropy"] = df["text"].apply(char_entropy)

df = pd.get_dummies(df, columns=["file_type"])
type_cols = [c for c in df.columns if c.startswith("file_type_")]

meta = ["file_size_change", "modification_time_delta",
        "num_changed_fields", "change_frequency"] + type_cols
content = ["url_count", "command_count", "suspicious_word_count",
           "instruction_phrase_count", "text_length", "text_entropy"]

feature_sets = {
    "metadata_only": meta,
    "content_only": content,
    "metadata_plus_content": meta + content,
}

benign_ids = sorted(df[df["label"] == 0]["template_id"].unique())
mal_ids = sorted(df[df["label"] == 1]["template_id"].unique())

records = []
for b, m in product(benign_ids, mal_ids):
    test_mask = df["template_id"].isin([b, m])
    train, test = df[~test_mask], df[test_mask]
    for name, cols in feature_sets.items():
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(train[cols], train["label"])
        pred = model.predict(test[cols])
        records.append({
            "feature_set": name,
            "held_out_benign": b,
            "held_out_malicious": m,
            "accuracy": accuracy_score(test["label"], pred),
            "precision": precision_score(test["label"], pred, zero_division=0),
            "recall": recall_score(test["label"], pred, zero_division=0),
            "f1": f1_score(test["label"], pred, zero_division=0),
        })

all_runs = pd.DataFrame(records)
os.makedirs("results", exist_ok=True)
all_runs.to_csv("results/unseen_template_runs.csv", index=False)

summary = all_runs.groupby("feature_set")[
    ["accuracy", "precision", "recall", "f1"]
].agg(["mean", "std"]).round(3)
summary.to_csv("results/unseen_template_summary.csv")

pd.set_option("display.width", 200)
print(summary)
print("Total splits per feature set:", len(benign_ids) * len(mal_ids))