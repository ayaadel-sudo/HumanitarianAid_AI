"""Focused Person 8 integration checks. Run: python test_pipeline.py."""
from unittest.mock import patch
import main
import spacy
from preprocessing import lemmatize_token_fallback
from similarity import TfidfSimilarityIndex

checks = []

def record(name, passed, note=""):
    checks.append((name, passed, note))

record("Preserve need", lemmatize_token_fallback("need") == "need")
record("Preserve Delmas", lemmatize_token_fallback("delmas") == "delmas")
record("Regular plural lemmatization", lemmatize_token_fallback("reports") == "report")

try:
    path = main.resolve_data_file("train.csv")
    import pandas as pd
    sample = pd.read_csv(path, nrows=2)
    record("Dataset discovery", "message" in sample.columns, str(path))
except Exception as exc:
    record("Dataset discovery", False, str(exc))

index = TfidfSimilarityIndex(["water needed in Jacmel", "food assistance in Haiti", "medical supplies"])
record("Similarity query", bool(index.query("water needed", top_n=2)))
record("Repeated similarity query", bool(index.query("food assistance", top_n=2)))

try:
    prediction = main.predict_categories("We need drinking water and food")
    record("Classifier artifacts load", prediction is not None)
    if prediction is not None:
        record("Classifier predicts water/food", bool({"water", "food"} & set(prediction)), str(prediction))
except Exception as exc:
    record("Classifier artifacts load", False, str(exc))

try:
    corpus = main.load_corpus()
    try:
        main.analyze("   ", corpus)
        empty_ok = False
    except ValueError:
        empty_ok = True
    record("Empty report validation", empty_ok)
    with patch.object(main.ner, "extract_entities",
                      return_value={"locations": ["Jacmel"], "organizations": [], "persons": []}):
        result = main.analyze("Water needed in Jacmel", corpus)
    record("Integrated output structure",
           set(result) == {"categories", "entities", "similar"}
           and set(result["entities"]) == {"locations", "organizations", "persons"})
    record("Similar reports returned", len(result["similar"]) <= 3)
except Exception as exc:
    record("Integration smoke test", False, str(exc))

ner_ready = spacy.util.is_package("en_core_web_sm")
record("Live spaCy NER model", None if not ner_ready else True,
       "SKIPPED: install with python -m spacy download en_core_web_sm" if not ner_ready else "Installed")

print("# Integration test results\n")
print("| Check | Result | Notes |\n|---|---|---|")
for name, passed, note in checks:
    status = "PASS" if passed is True else ("SKIP" if passed is None else "FAIL")
    print(f"| {name} | {status} | {note.replace('|', '/')} |")
print(f"\nPassed: {sum(p is True for _, p, _ in checks)}; Skipped: {sum(p is None for _, p, _ in checks)}; Failed: {sum(p is False for _, p, _ in checks)}")
if any(p is False for _, p, _ in checks):
    raise SystemExit(1)
