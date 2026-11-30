import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv("../results/baseline_results.csv")

os.makedirs("../figures", exist_ok=True)

metrics = ["accuracy", "precision", "recall", "f1"]

x = range(len(metrics))
width = 0.35

metadata_only = df[df["feature_set"] == "metadata_only"][metrics].values[0]
metadata_content = df[df["feature_set"] == "metadata_plus_content"][metrics].values[0]

plt.figure(figsize=(8, 5))

plt.bar(
    [i - width/2 for i in x],
    metadata_only,
    width=width,
    label="Metadata only"
)

plt.bar(
    [i + width/2 for i in x],
    metadata_content,
    width=width,
    label="Metadata + content"
)

plt.xticks(x, metrics)
plt.ylim(0.9, 1.01)
plt.ylabel("Score")
plt.title("Metadata-only vs Metadata + Content")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.savefig("figures/baseline_comparison.png", dpi=300, bbox_inches="tight")

print("Chart saved.")