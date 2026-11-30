import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("results/text_results.csv")

labels = {
    "metadata_only": "Metadata-only",
    "content_only": "Content-only",
    "metadata_plus_content": "Metadata + content",
}
metrics = ["accuracy", "precision", "recall", "f1"]
x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(8, 5))
for i, (key, name) in enumerate(labels.items()):
    row = df[df["feature_set"] == key].iloc[0]
    means = [row[m + "_mean"] for m in metrics]
    stds = [row[m + "_std"] for m in metrics]
    ax.bar(x + (i - 1) * width, means, width, yerr=stds, capsize=3, label=name)

ax.set_xticks(x)
ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1"])
ax.set_ylim(0.0, 1.1)
ax.set_ylabel("Score (mean ± std, 5-fold CV)")
ax.set_title("Template-generated text data: feature set comparison")
ax.legend(loc="lower right")
ax.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("figures/text_results_comparison.png", dpi=300)
print("Saved figures/text_results_comparison.png")