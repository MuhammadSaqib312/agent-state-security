# Content-Aware Detection of Malicious Persistent-State Modifications in Self-Hosted AI Agents

Exploratory study of detecting malicious persistent-state modifications in self-hosted AI agents. The Zenodo preprint compares metadata-only, regex-based, and combined features. This repository also includes later experiments with TF-IDF and sentence embeddings that are not in the preprint.

**Note:** This is a limited study using synthetic, template-generated data. Results are not evidence of real-world defense effectiveness.

## Setup

- Python 3.13, Windows
- Dependencies: pandas, scikit-learn, matplotlib, sentence-transformers
- Virtual environment: `venv\Scripts\activate`

## Data

1,000 synthetic records (500 benign, 500 malicious) generated from 8 benign and 7 malicious templates (`src/generate_text_data.py`), saved to `data/text_records.csv`.

## Held-Out Template Results

56 splits, each holding out one benign and one malicious template. Classifier: Random Forest (50 trees).

| Features | Mean accuracy |
|---|---|
| Metadata only | 0.802 |
| Regex content | 1.000* |
| TF-IDF | 0.746 |
| Metadata + TF-IDF | 0.775 |
| Sentence embeddings (all-MiniLM-L6-v2) | 0.695 |

\*The regex rules were written after inspecting all templates, so this score does not show generalization.

Neither TF-IDF nor embeddings outperformed the metadata-only baseline.

## Limitations

- Synthetic data, not real agent logs.
- Very small template set.
- No adversarial robustness testing.
- Paraphrase scripts and results in this repository are preliminary and should not be relied on: the test sets contain no benign samples.

## Files

- `src/generate_text_data.py`: data generation
- `src/train_text_models.py`: 5-fold cross-validation
- `src/train_unseen_templates.py`: held-out evaluation (metadata, regex)
- `src/train_tfidf.py`: held-out evaluation (TF-IDF)
- `src/train_embeddings_heldout.py`: held-out evaluation (embeddings)
- `results/`: CSV outputs
