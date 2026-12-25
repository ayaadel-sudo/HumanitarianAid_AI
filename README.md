# HumanitarianAid AI

Submit an English report and get its categories, named entities and similar reports, plus a summary of frequent locations and categories.

**Status:** the full pipeline works. The SVM is rebuilt with `build_model.py` until the team's saved files are available.

## Files
Put these in one folder: `main.py`, `app.py`, `test_pipeline.py`, `preprocessing.py`, `ner.py`, `similarity.py`, `train.csv`, `validation.csv`, `test.csv`, `build_model.py`.

## Setup
    pip install pandas scikit-learn nltk spacy streamlit
    python -m spacy download en_core_web_sm

## Run
    python build_model.py          # run once first
    python main.py                 # type one report
    python main.py --summary       # summary of test.csv
    streamlit run app.py           # web interface
    python test_pipeline.py        # tests

## Model
LinearSVC (C=0.5, balanced), TF-IDF unigrams and bigrams, one threshold per label, 34 labels. Settings come from the team's `Models.ipynb`.

## Interfaces
| Function | Input | Output |
|---|---|---|
| `preprocess_text(text)` | str | dict, uses `processed_text` |
| `extract_entities(text)` | original str | dict: `locations`, `organizations`, `persons` |
| `compute_tfidf_similarity(df, column, query_index, top_n)` | DataFrame | list of `index`, `text`, `score` |

## Demo (about 3 minutes)
1. Submit: "We are trapped at Delmas 33 in Port-au-Prince, we need water and food."
2. Explain the entities and the similar reports.
3. Submit an empty report to show error handling.
4. Open the summary.

## Limitations
- English only.
- A high similarity score does not mean two reports describe the same event.
- Location counts depend on NER accuracy.
