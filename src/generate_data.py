import pandas as pd
import numpy as np
import os

np.random.seed(42)

os.makedirs("../data", exist_ok=True)

n_benign = 500
n_malicious = 500

rows = []

for i in range(n_benign):
    malicious_like = np.random.rand() < 0.15

    if malicious_like:
        file_size_change = np.random.normal(180, 60)
        modification_time_delta = np.random.normal(80, 30)
        num_changed_fields = np.random.randint(3, 6)
        change_frequency = np.random.normal(3, 1)
        suspicious_keyword_count = np.random.poisson(2)
        url_count = np.random.poisson(1)
        instruction_like_phrase_count = np.random.poisson(2)
        entropy_change = np.random.normal(0.8, 0.2)
        text_length_change = np.random.normal(200, 60)
        dangerous_command_count = np.random.poisson(1)
    else:
        file_size_change = np.random.normal(40, 15)
        modification_time_delta = np.random.normal(400, 120)
        num_changed_fields = np.random.randint(1, 3)
        change_frequency = np.random.normal(1, 0.4)
        suspicious_keyword_count = np.random.poisson(0.2)
        url_count = np.random.poisson(0.1)
        instruction_like_phrase_count = np.random.poisson(0.2)
        entropy_change = np.random.normal(0.1, 0.05)
        text_length_change = np.random.normal(20, 10)
        dangerous_command_count = np.random.poisson(0.05)

    rows.append({
        "record_id": f"benign_{i}",
        "label": 0,
        "file_size_change": file_size_change,
        "modification_time_delta": modification_time_delta,
        "num_changed_fields": num_changed_fields,
        "change_frequency": change_frequency,
        "file_type": np.random.choice(["memory", "config", "log"]),
        "suspicious_keyword_count": suspicious_keyword_count,
        "url_count": url_count,
        "instruction_like_phrase_count": instruction_like_phrase_count,
        "entropy_change": entropy_change,
        "text_length_change": text_length_change,
        "dangerous_command_count": dangerous_command_count
    })

for i in range(n_malicious):
    subtle = np.random.rand() < 0.25

    if subtle:
        file_size_change = np.random.normal(80, 30)
        modification_time_delta = np.random.normal(250, 80)
        num_changed_fields = np.random.randint(1, 4)
        change_frequency = np.random.normal(1.5, 0.5)
        suspicious_keyword_count = np.random.poisson(1)
        url_count = np.random.poisson(0.5)
        instruction_like_phrase_count = np.random.poisson(1)
        entropy_change = np.random.normal(0.4, 0.15)
        text_length_change = np.random.normal(80, 30)
        dangerous_command_count = np.random.poisson(0.5)
    else:
        file_size_change = np.random.normal(350, 100)
        modification_time_delta = np.random.normal(25, 10)
        num_changed_fields = np.random.randint(5, 10)
        change_frequency = np.random.normal(6, 2)
        suspicious_keyword_count = np.random.poisson(5)
        url_count = np.random.poisson(4)
        instruction_like_phrase_count = np.random.poisson(5)
        entropy_change = np.random.normal(1.5, 0.3)
        text_length_change = np.random.normal(500, 120)
        dangerous_command_count = np.random.poisson(4)

    rows.append({
        "record_id": f"malicious_{i}",
        "label": 1,
        "file_size_change": file_size_change,
        "modification_time_delta": modification_time_delta,
        "num_changed_fields": num_changed_fields,
        "change_frequency": change_frequency,
        "file_type": np.random.choice(["memory", "config", "log"]),
        "suspicious_keyword_count": suspicious_keyword_count,
        "url_count": url_count,
        "instruction_like_phrase_count": instruction_like_phrase_count,
        "entropy_change": entropy_change,
        "text_length_change": text_length_change,
        "dangerous_command_count": dangerous_command_count
    })

df = pd.DataFrame(rows)
df.to_csv("data/synthetic_state_modifications.csv", index=False)

print("Dataset saved.")
print(df["label"].value_counts())