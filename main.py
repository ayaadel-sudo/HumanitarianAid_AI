"""HumanitarianAid AI - integration script (Person 8).

Keep next to: preprocessing.py, ner.py, similarity.py, train.csv, test.csv
Run:  python main.py                      (type a report)
      python main.py --report "text"      (one report)
      python main.py --summary            (summary of test.csv)

Categories are shown once these exist: models/vectorizer.joblib,
models/classifier.joblib, models/labels.json, models/thresholds.json
(create them with: python build_model.py).
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from functools import lru_cache

import ner
from preprocessing import preprocess_text
from similarity import compute_tfidf_similarity

HERE = Path(__file__).parent
MODELS = HERE / "models"


def clean(text):
    return preprocess_text(text)["processed_text"]


def load_corpus():
    df = pd.read_csv(HERE / "train.csv", low_memory=False)
    df = df.drop_duplicates(subset="message").reset_index(drop=True)
    df["processed_text"] = df["message"].map(clean)
    return df


@lru_cache(maxsize=1)
def load_model():
    import joblib
    return (joblib.load(MODELS / "vectorizer.joblib"), joblib.load(MODELS / "classifier.joblib"),
            json.loads((MODELS / "labels.json").read_text()))


def predict_categories(text):
    """List of predicted labels, or None while the model is not available."""
    files = [MODELS / n for n in ("vectorizer.joblib", "classifier.joblib", "labels.json", "thresholds.json")]
    if not all(f.exists() for f in files):
        return None
    vectorizer, model, labels = load_model()
    matrix = vectorizer.transform([clean(text)])
    if matrix.nnz == 0:
        return []
    thresholds = json.loads((MODELS / "thresholds.json").read_text())
    scores = model.decision_function(matrix)[0]
    return [name for name, score, limit in zip(labels, scores, thresholds) if score >= limit]


def find_similar(text, corpus, top_n=3):
    query = clean(text)
    if not query:
        return []
    data = corpus[["message", "processed_text"]].copy()
    data.loc[len(data)] = [text, query]
    found = compute_tfidf_similarity(data, "processed_text", len(data) - 1, top_n)
    return [{"text": data.at[r["index"], "message"], "score": round(float(r["score"]), 2)}
            for r in found if r["score"] > 0]


def analyze(text, corpus):
    text = (text or "").strip()
    if not text:
        raise ValueError("The report is empty.")
    return {"categories": predict_categories(text),
            "entities": ner.extract_entities(text),
            "similar": find_similar(text, corpus)}


def summarize(texts, top_n=10):
    """Most frequent locations (counted once per report) and predicted categories."""
    places, categories = Counter(), Counter()
    for found in ner.extract_entities_batch(texts):
        places.update(found["locations"])
    for text in texts:
        categories.update(predict_categories(text) or [])
    return {"locations": places.most_common(top_n),
            "categories": categories.most_common(top_n)}


def show(result):
    cats = result["categories"]
    print("Categories:", "model not added yet" if cats is None else ", ".join(cats) or "none")
    for key, values in result["entities"].items():
        print(f"{key.title()}:", ", ".join(values) or "none")
    print("Similar reports:")
    for item in result["similar"]:
        print(f"  {item['score']}  {item['text'][:120]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        texts = pd.read_csv(HERE / "test.csv", low_memory=False)["message"].fillna("").tolist()
        print(json.dumps(summarize(texts), indent=2))
        return
    text = args.report if args.report is not None else input("Report: ")
    try:
        show(analyze(text, load_corpus()))
    except ValueError as error:
        print(error)


if __name__ == "__main__":
    main()
