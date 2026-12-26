# Person 8 — Integration Review

**Review date:** 2026-12-26  
**Repository:** `ayaadel-sudo/HumanitarianAid_AI`

## Executive assessment

The project has the main building blocks for a useful humanitarian-report NLP demo: multi-label need classification, named-entity extraction, report similarity, and summary statistics. The SVM is the strongest overall classifier in the supplied comparison, but the project should be presented as a decision-support/demo system rather than an operational emergency-response authority.

## Model decision

The supplied `overall_model_comparison.csv` reports:

- SVM: Macro F1 **0.5374**, Weighted F1 **0.7510**, Micro F1 **0.7224**, Hamming Loss **0.0547**.
- Logistic Regression: Macro F1 0.5109, Weighted F1 0.7293, Micro F1 0.6842, Macro Recall **0.6892**.
- Naive Bayes: Macro F1 0.3490, Weighted F1 0.6267, Micro F1 0.5471.

SVM is the recommended overall choice because it leads on the three F1 aggregates and wins per-label F1 on 26/34 labels. Logistic Regression's stronger macro recall should be disclosed. Very low-support labels have unstable/weak results and need a limitations note.

## Integration observations

1. Root `main.py` connects preprocessing, classifier inference, NER, similarity, and summary generation.
2. `build_model.py` rebuilds the SVM and its vectorizer together, then tunes per-label thresholds on validation data. This is safer than mixing model and vectorizer artifacts from different runs.
3. Root `main.py` currently calls the TF-IDF implementation in root `similarity.py`. Person 7's `team_work/person 7/embeddings.py` contains a Sentence-Transformer approach, but it is not yet connected to the app. The team plan mentions embeddings, so this is a genuine integration gap.
4. The NER documentation reports that locations are more reliable than organizations and persons. Location counts are the most defensible NER summary; person entities should not be used for decisions.
5. The repository intentionally ignores CSV files and generated model files. As a result, the README must explain how to supply data and build models before a clean clone can run.
6. The fallback lemmatizer now preserves both `need` and `Delmas`. NER continues to receive the original report text, while classification and TF-IDF similarity receive processed text.

## Fixes and verification\n\n- Dataset resolution supports the repository root and `team_work/person_1_dataset/`.\n- The local SVM rebuild produced 206,599 TF-IDF features and test Macro F1 0.5490; this is distinct from the team's comparison CSV result.\n- The classifier and vectorizer are generated together, with label/threshold count checks at load time.\n- Similarity reuses a fitted TF-IDF corpus index instead of refitting for each query.\n- Missing spaCy `en_core_web_sm` produces an actionable installation message.\n- The automated smoke tests passed 13 checks; live NER was skipped because the spaCy language model was not installed.\n\n## Recommended final architecture

```text
Raw report
   |
   +--> Preprocessing --> TF-IDF vectorizer --> SVM multi-label classifier --> Need categories
   |
   +--> Original text --> spaCy + gazetteer --> Locations / organizations / persons
   |
   +--> Preprocessed text --> Similarity engine --> Similar reports
   |
   +--> Batch reports --> NER + classifier aggregation --> Summary
```

Keep the original message for NER. Do not use extracted person names or similarity scores as proof of identity, event linkage, or geographic truth.

## Next actions before submission

1. Install the required packages and `en_core_web_sm`, add the three data splits locally, and run `python build_model.py`.
2. Run `python test_pipeline.py` and retain the generated results from that exact environment.
3. Benchmark Person 7's embedding approach against TF-IDF for quality, latency, memory, and installation requirements before selecting a default.
4. Verify that the model's label order, vectorizer vocabulary, and threshold order are identical.
5. Demonstrate one normal report, one empty report, one report without a location, and the summary.
