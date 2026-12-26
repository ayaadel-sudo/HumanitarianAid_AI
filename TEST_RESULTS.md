# Integration test results

**Review date:** 2026-12-26  
**Role:** Person 8 — System Integration, Testing, and Final Summary

The recorded local verification used the uploaded dataset splits placed in `team_work/person_1_dataset/`. The SVM was rebuilt with a vectorizer fitted in the same run. The current test script contains 12 checks when model artifacts are present: 11 passed and the live spaCy NER check was skipped because the language model was unavailable in that review environment.

| Check | Result | Notes |
|---|---|---|
| Preserve `need` | PASS | No longer reduced to `ne`. |
| Preserve `Delmas` | PASS | Proper-name ending is preserved. |
| Regular plural lemmatization | PASS | e.g. `reports` becomes `report`. |
| Dataset discovery | PASS | Finds the team's nested dataset folder. |
| SVM training | PASS | 34 labels; 206,599 TF-IDF features. |
| Local rebuild test Macro F1 | PASS | 0.5490; separate from supplied comparison CSV metrics. |
| Model artifact loading | PASS | Matching vectorizer, classifier, labels, thresholds. |
| Water/food smoke prediction | PASS | Both categories appeared in the smoke prediction. |
| Similarity repeated queries | PASS | Reuses the fitted corpus index. |
| Empty input validation | PASS | Raises a clear ValueError. |
| Integrated output structure | PASS | Integration smoke test used a mocked NER result. |
| Live spaCy NER | SKIP | `en_core_web_sm` is not installed in the review environment. |

## Reproduce

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python build_model.py
python test_pipeline.py
```

## Important distinction

The 0.5490 Macro F1 is from a fresh local rebuild. It is not claimed to reproduce the team's previously reported SVM Macro F1 of 0.5374. The two results must be reported separately.

Live NER must still be tested after installing the spaCy language model. TF-IDF similarity is lexical similarity, not event verification. The Sentence-Transformer implementation from Person 7 remains a separate experiment and has not replaced the current TF-IDF integration.
