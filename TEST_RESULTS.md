# Integration and test status

**Review date:** 2026-12-26  
**Role:** Person 8 — System Integration, Testing, and Final Summary

## Verification status

The previous project test log recorded the checks below as passing in its local working environment. They are retained as historical results, not represented as a fresh end-to-end run from a clean GitHub clone.

| Test case | Previously recorded result | Notes |
|---|---|---|
| Normal report: location, organization, similar reports | PASS | Requires the spaCy English model and training CSV. |
| ALL-CAPS report | PASS | Requires the spaCy English model. |
| Report with no location | PASS | Requires the spaCy English model. |
| Symbols-only report | PASS | Similarity should return an empty list without crashing. |
| Empty report / whitespace-only report | PASS | Input validation. |
| Category prediction | PASS (local model available) | Requires generated model artifacts under `models/`. |
| Location summary | PASS | Requires the spaCy English model. |
| Preprocessing preserves the word `need` | PASS in current GitHub version | The current `preprocessing.py` excludes `eed` words from the naive `-ed` suffix rule. |

## Clean-clone reproducibility blockers

A complete end-to-end run could not be independently confirmed from the tracked repository contents alone:

1. `train.csv`, `validation.csv`, and `test.csv` are excluded by `.gitignore`.
2. The trained model artifacts under `models/` are excluded by `.gitignore`.
3. NER requires the separately installed spaCy package model `en_core_web_sm`.
4. The analysis environment used for this review did not have `en_core_web_sm` installed, so NER runtime tests were not rerun here.

The Python files passed syntax compilation during review. This is a syntax check only, not a substitute for the full runtime test.

## Known issues / follow-up

| Issue | Impact | Status |
|---|---|---|
| `Delmas` becomes `delma` in the fallback lemmatizer | Can alter the token used for classification/similarity; NER uses original text, so its gazetteer match is unaffected. | Open; protect proper names or use a validated lemmatizer. |
| Person 7's embedding module is not called by root `main.py` | The app currently uses TF-IDF cosine similarity rather than the Sentence-Transformer implementation described in the team plan. | Open; integrate after performance/dependency testing. |
| Model/vectorizer consistency | A vectorizer must be the exact fitted vectorizer used by the classifier. Do not mix separately generated feature spaces. | Rebuild the vectorizer and classifier together using `build_model.py`, or obtain the matching saved artifacts. |
| Data and model files are not tracked | A fresh clone cannot run until local data is added and the model is built. | Documented in README. |

## Person 8 acceptance checklist

- [x] Locate and review the integration repository and Person 8 ZIP.
- [x] Review the model-comparison evidence and record a defensible model choice.
- [x] Document the end-to-end pipeline and clean-clone prerequisites.
- [x] Separate recorded local test results from checks independently reproduced during this review.
- [ ] Run the full pipeline on a machine with the three CSV splits, generated model artifacts, and spaCy model installed.
- [ ] Decide whether Sentence-Transformer similarity should replace or complement TF-IDF after benchmarking.
- [ ] Confirm final outputs and limitations with the team before submission.
