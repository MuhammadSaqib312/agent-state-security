# Content-Aware Detection of Malicious Persistent-State Modifications in Self-Hosted AI Agents

Exploratory study comparing metadata-only, keyword-based, TF-IDF, and semantic embedding approaches for detecting malicious persistent-state modifications in self-hosted AI agents.

## Motivation

Self-hosted AI agents store persistent state (memory, config, logs) that can be modified by prompt injection or other attacks. This study explores whether content-aware features improve detection over metadata-only baselines.

**Note:** This is a limited, exploratory study using synthetic template-generated data. Results do not constitute evidence of real-world defense effectiveness.

## Setup

- Python 3.13, Windows
- Dependencies: pandas, scikit-learn, matplotlib, sentence-transformers
- Virtual environment: `venv\Scripts\activate`

## Data

Synthetic records generated from 8 benign and 7 malicious templates (`src/generate_text_data.py`), 500 records each, saved to `data/text_records.csv`.

## Experiments

1. **Metadata-only baseline** — file size, timing, change frequency features
2. **Regex keyword features** — hand-picked suspicious patterns
3. **TF-IDF** — word n-gram features
4. **Sentence embeddings** — `all-MiniLM-L6-v2` semantic embeddings

Evaluation:
- Template-held-out: 56 splits (8 benign x 7 malicious templates held out)
- Paraphrase test: 7 reworded malicious templates

## Results

| Approach | Template-held-out Accuracy | Paraphrase Accuracy |
|---|---|---|
| Metadata-only | 0.802 | 1.0 (artifact) |
| Regex keywords | 1.000 | 0.000 |
| TF-IDF | 0.746 | 0.857 |
| Embeddings | 0.695 | 1.000 |

## Key Findings

- Regex keyword features memorize template-specific vocabulary; they fail completely on paraphrased attacks.
- TF-IDF offers a balanced middle ground but does not excel on either test.
- Semantic embeddings generalize best to paraphrases but struggle with template-held-out splits, likely due to the small template set (8 benign, 7 malicious).
- Metadata-only performance on paraphrase is an artifact of fixed synthetic values, not a real signal.

## Limitations

- Synthetic, template-generated data; not real-world agent logs.
- Very small template set (8 benign, 7 malicious), limiting generalization claims.
- Paraphrase test uses only 7 samples.
- No adversarial robustness testing beyond simple rewording.
- Results are exploratory and should not be interpreted as a deployable defense.

## Files

- `src/generate_text_data.py` — data generation
- `src/train_unseen_templates.py` — template-held-out evaluation (regex features)
- `src/test_paraphrase.py` — paraphrase test (regex features)
- `src/train_tfidf.py` — template-held-out evaluation (TF-IDF)
- `src/test_tfidf_paraphrase.py` — paraphrase test (TF-IDF)
- `src/test_embeddings.py` — paraphrase test (embeddings)
- `src/train_embeddings_heldout.py` — template-held-out evaluation (embeddings)
- `src/plot_comparison.py` — comparison chart
- `figures/comparison.png` — results chart
- `results/` — CSV outputs