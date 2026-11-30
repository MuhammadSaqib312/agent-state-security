import os
import math
from collections import Counter

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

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

y = df["label"]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ["accuracy", "precision", "recall", "f1"]

rows = []
for name, cols in feature_sets.items():
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    res = cross_validate(model, df[cols], y, cv=cv, scoring=scoring)
    row = {"feature_set": name}
    for m in scoring:
        row[m + "_mean"] = res["test_" + m].mean()
        row[m + "_std"] = res["test_" + m].std()
    rows.append(row)

results = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
results.to_csv("results/text_results.csv", index=False)

pd.set_option("display.width", 200)
print(results[["feature_set", "accuracy_mean", "precision_mean",
               "recall_mean", "f1_mean", "f1_std"]].round(3))