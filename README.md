# HumanitarianAid AI

[![Open in Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ayaadel-sudo/HumanitarianAid_AI/blob/main/notebooks/Run_Project_in_Colab.ipynb)

An NLP system for analyzing English humanitarian and disaster reports. It combines multi-label need classification, named-entity recognition (NER), report similarity, and report-level summaries.

## Start here

**Recommended environment: Google Colab.** You do not need to run the project through the VS Code terminal.

1. Open the [Google Colab notebook](https://colab.research.google.com/github/ayaadel-sudo/HumanitarianAid_AI/blob/main/notebooks/Run_Project_in_Colab.ipynb).
2. Run the cells from top to bottom.
3. Upload the three dataset files when prompted: `train.csv`, `validation.csv`, and `test.csv`.
4. The notebook installs dependencies, trains the SVM and its matching TF-IDF vectorizer, runs integration checks, and demonstrates a report analysis.

The notebook does not change or delete anything in the original Google Drive folders. Colab works on its own temporary runtime; save any outputs you need before disconnecting.

## What does train / validation / test mean?

These are three different parts of the same labelled dataset. They must not be treated as interchangeable.

| Split | Purpose | Used for |
|---|---|---|
| `train.csv` | Teach the model patterns | Fit the TF-IDF vectorizer and SVM |
| `validation.csv` | Make model decisions without touching the final test set | Select one classification threshold per label |
| `test.csv` | Final, held-out evaluation | Report performance after training and threshold selection |

**Important:** do not train on the test set or use it to tune thresholds. Keep the same row/label alignment in each split.

Each CSV must contain a `message` column and the 34 target columns from `related` through `direct_report`. The notebook checks the files before training.

## Project pipeline

```text
Raw humanitarian report
        |
        +--> Preprocessing --> TF-IDF --> SVM multi-label classifier --> Need categories
        |
        +--> Original report --> spaCy + gazetteer --> Locations / organizations / persons
        |
        +--> Processed report --> TF-IDF cosine similarity --> Similar reports
        |
        +--> Multiple reports --> Summary of frequent locations and predicted needs
```

## Repository map

| Path | Responsibility |
|---|---|
| `main.py` | Person 8: connects the modules and exposes the analysis functions |
| `preprocessing.py` | Text cleaning, tokenization, stop-word removal and fallback lemmatization |
| `build_model.py` | Trains the multi-label SVM and saves the matching vectorizer, labels and thresholds |
| `ner.py` | Person 6: extracts locations, organizations and persons from original text |
| `similarity.py` | TF-IDF cosine similarity with a reusable fitted index |
| `app.py` | Optional Streamlit user interface |
| `notebooks/` | Main Colab run notebook and reproducible experiments |
| `team_work/` | Original team notebooks, member work and supporting documentation |
| `docs/` | [Project guide](docs/PROJECT_GUIDE.md): architecture, data splits and evaluation notes |
| `test_pipeline.py` | Person 8 integration smoke tests |
| `TEST_RESULTS.md` | Test status and known limitations |
| `requirements.txt` | Python dependencies |

The original member folders are retained under `team_work/`. The root integration files are kept at the repository root because the application imports them directly.

## Model comparison (team experiment)

The supplied team comparison reported:

| Model | Macro F1 | Weighted F1 | Micro F1 | Macro Recall |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.5109 | 0.7293 | 0.6842 | **0.6892** |
| Naive Bayes | 0.3490 | 0.6267 | 0.5471 | 0.4360 |
| **SVM** | **0.5374** | **0.7510** | **0.7224** | 0.6288 |

SVM is the strongest overall candidate on the three F1 aggregates and has the best per-label F1 on 26 of 34 labels. Logistic Regression has higher Macro Recall, so it may be preferable if finding more positive labels is the priority. Rare labels remain difficult.

A separate Person 8 local rebuild reported Macro F1 **0.5490** with 206,599 TF-IDF features. This is a different training run and must not be presented as the same experiment as the comparison table above.

## NER evaluation notes

The Person 6 documentation reports that, in a manual review of 60 reports, 28/30 sampled location entities were correct, 8/17 organization entities were correct, and 2/5 person entities were correct. The sample is small and indicative only. Locations are the most reliable NER output; organization and person extraction need caution.

## Data and generated model files

The CSV datasets and generated model artifacts are not committed to GitHub. This is intentional: the data files are excluded by `.gitignore`, and trained artifacts are rebuilt by the notebook.

The model build creates `models/vectorizer.joblib`, `models/classifier.joblib`, `models/labels.json`, and `models/thresholds.json`. These must be generated together; never mix a classifier with a vectorizer from another run.

## Optional local run

If Python works in your local environment, use Python 3.10 or 3.11:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python build_model.py
python test_pipeline.py
streamlit run app.py
```

Put the three CSV files in `team_work/person_1_dataset/` or beside `main.py`. If your VS Code terminal is not working, use the Colab notebook instead.

## Limitations

- English-language reports only.
- The hand-built place gazetteer is tuned to the project dataset and will not generalize automatically.
- NER locations are more reliable than organizations and persons.
- TF-IDF similarity measures lexical overlap; it does not prove two reports describe the same incident.
- Person 7's Sentence-Transformer experiment is preserved in `team_work/person 7/`, but is not yet the default similarity engine in the integrated app.
- This is an academic decision-support prototype, not an operational emergency-response authority.

## Person 8 — Integration, testing and final summary

Person 8 is responsible for connecting the member modules, checking input/output compatibility, making the project runnable, testing the integrated flow, and documenting model decisions and limitations.
