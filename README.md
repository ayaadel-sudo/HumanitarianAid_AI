# HumanitarianAid AI

An NLP system for analyzing English humanitarian/disaster reports. Given a report, the integration layer can return predicted need categories, named entities (locations, organizations, people), similar reports, and a summary of frequent locations/categories.

> **Project status:** the integration code is in the repository, but a fresh clone is not self-contained yet. The dataset CSVs and trained model artifacts are intentionally excluded by `.gitignore`; add the required local files before running the full application. See [Setup](#setup).

## Pipeline

1. **Preprocessing (Person 2):** normalize text, tokenize, remove stop words while preserving negation, and create the processed text used by downstream models.
2. **Feature extraction (Person 3):** Bag of Words and TF-IDF unigram/bigram representations.
3. **Classification (Persons 4–5):** multi-label Logistic Regression, Naive Bayes, and SVM experiments.
4. **NER (Person 6):** spaCy plus a small dataset-specific place/organization rule layer.
5. **Similarity (Person 7):** TF-IDF cosine similarity is currently called by the root integration script. A Sentence-Transformer embedding implementation is also present under `team_work/person 7/embeddings.py`, but is **not yet wired into the main application**.
6. **System integration (Person 8):** command-line interface, Streamlit app, model loading, report analysis, summary, and end-to-end tests.

## Repository layout

- Root: integration modules (`main.py`, `app.py`, `ner.py`, `preprocessing.py`, `similarity.py`, `build_model.py`).
- `team_work/`: team notebooks, documentation, and supporting work.
- `TEST_RESULTS.md`: recorded test status and verification limitations.
- `INTEGRATION_REVIEW.md`: Person 8 integration review and remaining actions.

## Setup

Use Python 3.10 or 3.11 in a virtual environment.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Required local data

Place these files either beside `main.py` (repository root) or in `team_work/person_1_dataset/` (the integration code searches both locations):

- `train.csv`
- `validation.csv`
- `test.csv`

They are not committed because CSV files are ignored by `.gitignore`. The expected split sizes are 21,046 training rows, 2,573 validation rows, and 2,629 test rows. Each file must contain a `message` column and the target-label columns.

### Build and run

```bash
python build_model.py
python main.py --report "We are trapped at Delmas 33 in Port-au-Prince, we need water and food. Red Cross please help."
python main.py --summary
streamlit run app.py
python test_pipeline.py
```

The model build creates local files under `models/` (`vectorizer.joblib`, `classifier.joblib`, `labels.json`, and `thresholds.json`). These generated artifacts are also ignored by Git and must be rebuilt locally.

## Model selection

The team's saved test-set comparison reports:

| Model | Macro F1 | Weighted F1 | Micro F1 | Macro Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.5109 | 0.7293 | 0.6842 | **0.6892** |
| Naive Bayes | 0.3490 | 0.6267 | 0.5471 | 0.4360 |
| **SVM** | **0.5374** | **0.7510** | **0.7224** | 0.6288 |

SVM is the strongest overall candidate on Macro F1, Weighted F1, and Micro F1, and it has the best per-label F1 for 26 of 34 labels. Logistic Regression has higher Macro Recall, so model choice depends on the evaluation priority. Rare labels remain difficult; do not describe the classifier as perfect.

The integration rebuild fits the vectorizer and classifier together and selects one threshold per label on validation data. A local rebuild in the review environment produced 206,599 TF-IDF features and test Macro F1 0.5490; this is a separate run, not a reproduction of the team's comparison CSV.

## Important limitations / pending integration work

- English-language text only.
- The NER module's manual review found locations more reliable than organizations or persons. Use locations as the main geographic signal; do not use person extraction for operational decisions.
- The place gazetteer is hand-built for this dataset and will not generalize automatically.
- TF-IDF similarity is lexical similarity, not proof that two reports describe the same event or location.
- Person 7's Sentence-Transformer embedding implementation is present but not yet integrated into the app's default similarity path.
- Data CSVs and trained model artifacts are not committed; a fresh clone needs the local setup above.
- See `INTEGRATION_REVIEW.md` for specific checks and remaining work.

## Demo flow

1. Submit a short report requesting water/food and mentioning a location.
2. Explain the predicted categories separately from extracted entities.
3. Show the most similar reports and clarify that similarity is not event verification.
4. Show the summary and explain that counts refer to reports/messages, not unique affected people.


## Integration fixes

- Dataset discovery accepts the repository root or `team_work/person_1_dataset/`.
- Preprocessing preserves `need` and proper-name endings such as `Delmas`.
- TF-IDF similarity reuses a fitted corpus index across queries.
- Missing spaCy `en_core_web_sm` produces an actionable installation message.
