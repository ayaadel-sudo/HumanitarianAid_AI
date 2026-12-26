# HumanitarianAid AI

An NLP system for humanitarian reports. Given an English report, the pipeline aims to return predicted need categories, named entities, similar reports, and aggregate summaries.

## Current integration status

The Person 8 integration code is present in this repository. The model comparison table in `Models/overall_model_comparison.csv` selects **SVM** on the reported test metrics: Macro F1 0.5374, Weighted F1 0.7510, and Micro F1 0.7224. This is a comparative result, not evidence that every category is reliable.

**Important reproducibility note:** the supplied precomputed TF-IDF matrices contain 206,511 features, while rebuilding a vectorizer from the raw CSVs with the current Person 8 preprocessing produces a different feature space (206,297 features in the integration check). The model comparison notebook uses `processed_text` from preprocessed CSVs. Therefore, `build_model.py` is a fallback rebuild, not a bit-for-bit reproduction of the reported model until the exact preprocessing outputs/vectorizer and trained model artifacts are supplied.

## Project files

Keep these integration files together:
- `main.py` — orchestrates classification, NER, similarity, and summary.
- `preprocessing.py` — text normalization used by the integration script.
- `ner.py` — spaCy-based entity extraction (Person 6).
- `similarity.py` — TF-IDF cosine similarity (Person 7).
- `build_model.py` — fallback SVM training script.
- `app.py` — Streamlit interface.
- `test_pipeline.py` — integration checks.

The runtime expects `train.csv`, `validation.csv`, and `test.csv` in the repository root. In the supplied project archive, these files are under `person_1_dataset/`; copy them to the root before running the commands below. They are not currently tracked at the repository root.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

## Run

```bash
python build_model.py
python main.py
python main.py --report "We need drinking water and food in Delmas."
python main.py --summary
streamlit run app.py
python test_pipeline.py
```

Run `build_model.py` once before category prediction if the `models/` artifacts are not already present.

## Model selection

The supplied comparison reports:
- SVM: Macro F1 0.5374, Weighted F1 0.7510, Micro F1 0.7224.
- Logistic Regression: Macro F1 0.5109, Weighted F1 0.7293, Micro F1 0.6842.
- Naive Bayes: Macro F1 0.3490, Weighted F1 0.6267, Micro F1 0.5471.

SVM is the strongest overall candidate on these three F1 measures. Logistic Regression has higher Macro Recall (0.6892 vs SVM 0.6288), so the choice depends on whether recall or overall F1 is the priority. Rare labels remain weak and must be reported as a limitation.

## Known limitations

- English-only processing.
- NER requires the separate `en_core_web_sm` spaCy model.
- Similarity scores indicate lexical similarity, not proof that reports describe the same event.
- Similarity currently fits TF-IDF for each query; this is correct for the prototype but can be optimized.
- Rare labels have very small support and unstable per-label scores.
- The current fallback training script does not reproduce the exact feature space used by the comparison notebook.
