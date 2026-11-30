import os
import pandas as pd
import matplotlib.pyplot as plt

results = {
    "Regex (template-heldout)": (1.000, 0.000),
    "Regex (paraphrase)": (0.000, 0.000),
    "TF-IDF (template-heldout)": (0.746, 0.229),
    "TF-IDF (paraphrase)": (0.857, 0.000),
    "Embeddings (template-heldout)": (0.695, 0.263),
    "Embeddings (paraphrase)": (1.000, 0.000),
    "Metadata (template-heldout)": (0.802, 0.023),
}

names = list(results.keys())
acc = [v[0] for v in results.values()]
std = [v[1] for v in results.values()]

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(names, acc, yerr=std, capsize=5, color=["#e74c3c", "#e74c3c", "#3498db", "#3498db", "#2ecc71", "#2ecc71", "#95a5a6"])
ax.set_ylabel("Accuracy")
ax.set_title("Content-Aware Detection: Approach Comparison")
ax.set_ylim(0, 1.1)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
os.makedirs("figures", exist_ok=True)
plt.savefig("figures/comparison.png", dpi=150)
print("Saved figures/comparison.png")