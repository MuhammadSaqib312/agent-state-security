import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import os

df = pd.read_csv("../data/synthetic_state_modifications.csv")

metadata_features = [
    "file_size_change",
    "modification_time_delta",
    "num_changed_fields",
    "change_frequency",
    "file_type"
]

content_features = [
    "suspicious_keyword_count",
    "url_count",
    "instruction_like_phrase_count",
    "entropy_change",
    "text_length_change",
    "dangerous_command_count"
]

df_encoded = pd.get_dummies(df, columns=["file_type"])

X_meta = df_encoded[[
    "file_size_change",
    "modification_time_delta",
    "num_changed_fields",
    "change_frequency",
    "file_type_config",
    "file_type_log",
    "file_type_memory"
]]

X_meta_content = df_encoded[metadata_features[:-1] + content_features + [
    "file_type_config",
    "file_type_log",
    "file_type_memory"
]]

y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X_meta, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

meta_results = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred)
}

X_train, X_test, y_train, y_test = train_test_split(
    X_meta_content, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

meta_content_results = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "f1": f1_score(y_test, y_pred)
}

os.makedirs("../results", exist_ok=True)

results = pd.DataFrame([
    {"feature_set": "metadata_only", **meta_results},
    {"feature_set": "metadata_plus_content", **meta_content_results}
])

results.to_csv("results/baseline_results.csv", index=False)

print(results)