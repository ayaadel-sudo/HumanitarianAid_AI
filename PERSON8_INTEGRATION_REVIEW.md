# Person 8 — Integration Review

## Scope reviewed

Reviewed the supplied team archive and Person 8 integration package: `main.py`, `app.py`, `preprocessing.py`, `ner.py`, `similarity.py`, `build_model.py`, `test_pipeline.py`, model comparison CSVs, feature matrices, and the model/feature-extraction notebooks.

## Model decision

The supplied `overall_model_comparison.csv` reports:

| Model | Macro F1 | Weighted F1 | Micro F1 | Macro Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.5109 | 0.7293 | 0.6842 | 0.6892 |
| Naive Bayes | 0.3490 | 0.6267 | 0.5471 | 0.4360 |
| SVM | **0.5374** | **0.7510** | **0.7224** | 0.6288 |

SVM is the recommended overall model when Macro/Weighted/Micro F1 are the selection criteria. Logistic Regression has higher Macro Recall, so SVM should not be described as best on every metric. The per-label comparison reports SVM winning 26 of 34 labels, while Logistic Regression wins 8.

## Reproducibility issue — must be resolved before final submission

The feature-extraction notebook creates TF-IDF from `processed_text` in `train_preprocessed.csv`, `validation_preprocessed.csv`, and `test_preprocessed.csv`. Those preprocessed CSVs are not present in the supplied archive. The saved TF-IDF matrices have shape `(21046, 206511)`.

The Person 8 `build_model.py` fallback starts from raw CSV `message` and applies the Person 8 `preprocessing.py`. In an integration rebuild, that generated 206,297 features rather than 206,511. This confirms that the fallback feature space is not identical to the saved team feature space. The team should provide the exact preprocessed CSVs and matching vectorizer/model/threshold artifacts, or explicitly document that the final model was retrained using the fallback pipeline and report its fresh test metrics.

Do not mix a model trained on one vectorizer with a different vectorizer at inference time.

## Test status

- The fallback `build_model.py` completed successfully in the review environment: 34 labels, 206,297 features, test Macro F1 0.5535. This is a new fallback-run result, not the supplied comparison-table result.
- The end-to-end test script could not complete in the review environment because spaCy's `en_core_web_sm` model was not installed. Install it with `python -m spacy download en_core_web_sm` and rerun `python test_pipeline.py`.
- The uploaded Person 8 archive contains an older preprocessing version that changes `need` to `ne`. The current GitHub `preprocessing.py` includes the `eed` safeguard; direct verification with the current version preserves `need`.
- The fallback lemmatizer still changes some proper nouns ending in `s` (for example, `delmas` to `delma`). NER receives original text, but classification/similarity may be affected. Review with Person 2 before treating preprocessing as final.

## Integration observations

1. `main.py` connects classification, NER, similarity, and summaries in one analysis result.
2. `ner.py` uses the original report text, which is appropriate because aggressive lowercasing/lemmatization can damage entity boundaries.
3. `similarity.py` builds a separate TF-IDF space for similarity. This is independent of the classifier's vectorizer; that is acceptable as a separate similarity component, but should be documented.
4. The CLI and Streamlit app expect `train.csv`, `validation.csv`, and `test.csv` at repository root. In the supplied archive they are under `person_1_dataset/`; copy them to root before running.
5. The current integration test file writes a result report. Always regenerate it after running tests; do not retain old PASS results as if they were run in a new environment.

## Person 8 final checklist

- [ ] Obtain the exact preprocessed CSVs and trained SVM/vectorizer/label/threshold artifacts from the modeling team.
- [ ] Verify that feature counts and label order match between training and inference.
- [ ] Install spaCy model and rerun end-to-end tests.
- [ ] Re-run per-label and overall metrics on the untouched test split.
- [ ] Check the rare-label limitations and include examples in the final presentation.
- [ ] Confirm the dataset placement and setup instructions on a clean machine.
