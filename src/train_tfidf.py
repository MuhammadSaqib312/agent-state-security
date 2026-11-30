import os
from itertools import product

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/text_records.csv")

df = pd.get_dummies(df, columns=["file_type"], drop_first=False)
type_cols = ["file_type_config", "file_type_log", "file_type_memory"]

meta = ["file_size_change", "modification_time_delta",
        "num_changed_fields", "change_frequency"] + type_cols

benign_ids = sorted(df[df["label"] == 0]["template_id"].unique())
mal_ids = sorted(df[df["label"] == 1]["template_id"].unique())

records = []
for b, m in product(benign_ids, mal_ids):
    test_mask = df["template_id"].isin([b, m])
    train, test = df[~test_mask], df[test_mask]
    for name, use_text in {"metadata_only": False, "tfidf_only": True,
                           "metadata_plus_tfidf": True}.items():
        if use_text:
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(max_features=500, ngram_range=(1, 2))),
                ("clf", RandomForestClassifier(n_estimators=50, random_state=42)),
            ])
            if name == "metadata_plus_tfidf":
                # combine meta + tfidf via FeatureUnion is complex; use stacked approach
                from sklearn.compose import ColumnTransformer
                from sklearn.preprocessing import StandardScaler
                ct = ColumnTransformer([
                    ("num", StandardScaler(), meta),
                    ("text", TfidfVectorizer(max_features=500, ngram_range=(1, 2)), "text"),
                ])
                pipe = Pipeline([("ct", ct), ("clf", RandomForestClassifier(n_estimators=50, random_state=42))])
                pipe.fit(train[meta + ["text"]], train["label"])
                pred = pipe.predict(test[meta + ["text"]])
            else:
                pipe.fit(train["text"], train["label"])
                pred = pipe.predict(test["text"])
        else:
            model = RandomForestClassifier(n_estimators=50, random_state=42)
            model.fit(train[meta], train["label"])
            pred = model.predict(test[meta])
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
all_runs.to_csv("results/tfidf_runs.csv", index=False)

summary = all_runs.groupby("feature_set")[
    ["accuracy", "precision", "recall", "f1"]
].agg(["mean", "std"]).round(3)
summary.to_csv("results/tfidf_summary.csv")

pd.set_option("display.width", 200)
print(summary)
print("Total splits per feature set:", len(benign_ids) * len(mal_ids))