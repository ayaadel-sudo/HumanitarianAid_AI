# Project guide: data, pipeline and results

## 1. The three dataset splits

The project uses a multi-label dataset: one report can have more than one humanitarian need label.

- **Train:** fit the text vectorizer and classifier.
- **Validation:** choose a decision threshold for each label. This is model selection, not final evaluation.
- **Test:** evaluate the selected pipeline once on unseen examples.

Keep the raw rows and target labels aligned. Do not independently shuffle the messages and label columns. Do not train on test data.

## 2. What happens to one report?

1. The report is accepted as original English text.
2. preprocessing.py creates a normalized representation for classification and similarity.
3. The fitted TF-IDF vectorizer converts that representation into numeric features.
4. The One-vs-Rest Linear SVM predicts scores for the humanitarian need labels. Validation-selected thresholds convert scores into multi-label predictions.
5. ner.py receives the original report, not the lowercased/preprocessed version, because capitalization and context help entity extraction.
6. similarity.py compares the processed report with the training corpus using TF-IDF cosine similarity.
7. main.py returns categories, entities and similar reports. The summary function aggregates frequent locations and predicted categories across reports.

## 3. Why save the vectorizer with the classifier?

A fitted TF-IDF vectorizer defines the feature vocabulary and feature order. The classifier's coefficients are tied to that exact feature space. A different vectorizer—even one trained on the same text—may produce a different vocabulary size or ordering. Therefore build_model.py saves the vectorizer, classifier, label order and thresholds together in the same run.

Never combine a classifier from one training run with a vectorizer from another.

## 4. Model comparison and interpretation

The supplied team experiment reports:

| Model | Macro F1 | Weighted F1 | Micro F1 | Macro Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.5109 | 0.7293 | 0.6842 | **0.6892** |
| Naive Bayes | 0.3490 | 0.6267 | 0.5471 | 0.4360 |
| **SVM** | **0.5374** | **0.7510** | **0.7224** | 0.6288 |

SVM leads on the three F1 aggregates, while Logistic Regression has higher Macro Recall. Macro metrics give each label equal weight and can expose weak rare classes; weighted metrics give more influence to common labels. No single metric proves that a model is best for every use case.

A separate Person 8 rebuild previously reported Macro F1 0.5490. Keep that separate from the table above. The Colab notebook now prints Macro/Weighted/Micro F1, Macro Precision/Recall and Hamming Loss for its own fresh run.

## 5. NER reliability

The Person 6 notes report a small manual review of 60 reports: 28/30 sampled location entities, 8/17 organization entities, and 2/5 person entities were correct. This is a small indicative sample, not a comprehensive benchmark. Treat locations as the most reliable NER output. Do not use extracted person names as a decision signal.

## 6. Similarity is not event verification

TF-IDF cosine similarity measures overlap in weighted terms. Two reports can be lexically similar but refer to different events; reports about the same event can also use different words. Similarity results are suggestions for review, not proof of event identity.

## 7. Reproducible run

Use notebooks/Run_Project_in_Colab.ipynb. It clones the repository, installs dependencies, downloads the spaCy English model, accepts the three CSV splits, trains the SVM, runs integration smoke tests and demonstrates report analysis.

The Colab runtime is temporary. Download generated outputs or save them to Google Drive if you need them after the runtime disconnects. Dataset CSVs and model artifacts are deliberately not committed to this public repository.