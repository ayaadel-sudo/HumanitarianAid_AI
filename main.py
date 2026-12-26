"""HumanitarianAid AI integration entry point (Person 8)."""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import pandas as pd

import ner
from preprocessing import preprocess_text
from similarity import TfidfSimilarityIndex

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
DATA_DIRS = (HERE, HERE / "team_work" / "person_1_dataset", HERE / "person_1_dataset")


def resolve_data_file(filename):
    """Find a split in the repo root or the team's original dataset folder."""
    for folder in DATA_DIRS:
        candidate = folder / filename
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(folder / filename) for folder in DATA_DIRS)
    raise FileNotFoundError(
        f"Required data file '{filename}' was not found. Searched: {searched}. "
        "Place the dataset split beside main.py or in team_work/person_1_dataset/."
    )


def clean(text):
    return preprocess_text(text)["processed_text"]


def load_corpus():
    df = pd.read_csv(resolve_data_file("train.csv"), low_memory=False)
    if "message" not in df.columns:
        raise ValueError("train.csv must contain a 'message' column")
    df = df.drop_duplicates(subset="message").reset_index(drop=True)
    df["message"] = df["message"].fillna("").astype(str)
    df["processed_text"] = df["message"].map(clean)
    return df


@lru_cache(maxsize=1)
def load_model():
    import joblib
    required = [MODELS / n for n in ("vectorizer.joblib", "classifier.joblib", "labels.json", "thresholds.json")]
    missing = [p.name for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing model artifacts: " + ", ".join(missing) + ". Run python build_model.py first.")
    vectorizer = joblib.load(required[0])
    model = joblib.load(required[1])
    labels = json.loads(required[2].read_text(encoding="utf-8"))
    thresholds = json.loads(required[3].read_text(encoding="utf-8"))
    if len(labels) != len(thresholds):
        raise ValueError("labels.json and thresholds.json have different lengths")
    if len(getattr(model, "estimators_", [])) != len(labels):
        raise ValueError("Classifier output count does not match labels.json")
    return vectorizer, model, labels, thresholds


def predict_categories(text):
    files = [MODELS / n for n in ("vectorizer.joblib", "classifier.joblib", "labels.json", "thresholds.json")]
    if not all(f.exists() for f in files):
        return None
    vectorizer, model, labels, thresholds = load_model()
    matrix = vectorizer.transform([clean(text)])
    if matrix.nnz == 0:
        return []
    scores = model.decision_function(matrix)[0]
    return [name for name, score, limit in zip(labels, scores, thresholds) if score >= limit]


def find_similar(text, corpus, top_n=3):
    query = clean(text)
    if not query or corpus.empty:
        return []
    index = corpus.attrs.get("_tfidf_similarity_index")
    if index is None:
        index = TfidfSimilarityIndex(corpus["processed_text"].fillna("").tolist())
        corpus.attrs["_tfidf_similarity_index"] = index
    return [{"text": item["text"], "score": round(item["score"], 2)}
            for item in index.query(query, top_n=top_n)]


def analyze(text, corpus):
    text = (text or "").strip()
    if not text:
        raise ValueError("The report is empty.")
    return {"categories": predict_categories(text),
            "entities": ner.extract_entities(text),
            "similar": find_similar(text, corpus)}


def summarize(texts, top_n=10):
    places, categories = Counter(), Counter()
    for found in ner.extract_entities_batch(texts):
        places.update(set(found["locations"]))
    for text in texts:
        categories.update(predict_categories(text) or [])
    return {"locations": places.most_common(top_n), "categories": categories.most_common(top_n)}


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
        texts = pd.read_csv(resolve_data_file("test.csv"), low_memory=False)["message"].fillna("").tolist()
        print(json.dumps(summarize(texts), indent=2))
        return
    text = args.report if args.report is not None else input("Report: ")
    try:
        show(analyze(text, load_corpus()))
    except ValueError as error:
        print(error)


if __name__ == "__main__":
    main()
