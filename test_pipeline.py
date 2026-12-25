"""End-to-end tests. Run: python test_pipeline.py  (writes TEST_RESULTS.md)"""
import main

corpus = main.load_corpus()
MODEL = main.predict_categories("test") is not None
rows = []


def check(name, text, expected, passed):
    rows.append((name, text, expected, "PASS" if passed else "FAIL"))


def run(text):
    return main.analyze(text, corpus)


r = run("We are trapped at Delmas 33 in Port-au-Prince, we need water and food. Red Cross please help.")
check("Normal report", "Delmas 33 request", "Delmas, Port-au-Prince, Red Cross, 3 similar",
      {"Delmas", "Port-au-Prince"} <= set(r["entities"]["locations"])
      and "Red Cross" in r["entities"]["organizations"] and len(r["similar"]) == 3)
r = run("HELP US IN JACMEL")
check("All capitals", "HELP US IN JACMEL", "Jacmel found", "Jacmel" in r["entities"]["locations"])
r = run("Thank you very much")
check("No location", "Thank you very much", "No locations", r["entities"]["locations"] == [])
r = run("!!! ??? ...")
check("Symbols only", "!!! ??? ...", "No similar reports, no crash", r["similar"] == [])
for name, text in (("Empty report", ""), ("Spaces only", "   ")):
    try:
        run(text)
        ok = False
    except ValueError:
        ok = True
    check(name, repr(text), "Clear error message", ok)
if MODEL:
    r = run("We need drinking water and food")
    check("Categories", "We need drinking water and food", "water and food predicted",
          {"water", "food"} <= set(r["categories"]))
s = main.summarize(["Help in Jacmel", "Water needed in Jacmel", "Food in Leogane"])
check("Location summary", "3 short reports", "Jacmel = 2", dict(s["locations"]).get("Jacmel") == 2)
cleaned = main.clean("we need water")
check("Preprocessing keeps 'need'", "we need water", "'need' stays", "need" in cleaned.split())

with open("TEST_RESULTS.md", "w") as f:
    f.write("# End-to-end test results\n\n")
    f.write(f"Classifier loaded: {'yes' if MODEL else 'no (category prediction NOT tested)'}\n\n")
    f.write("| Test | Input | Expected | Result |\n|---|---|---|---|\n")
    for row in rows:
        f.write("| " + " | ".join(row) + " |\n")
    f.write("""
## Integration bugs and fixes

| Bug | Owner | Status / fix |
|---|---|---|
| "need" was cleaned to "ne" | Person 2 (fixed during integration) | Fixed: words ending in "eed" are kept; model rebuilt |
| "Delmas" is cleaned to "delma" (final "s" removed) | Person 2 | Known limitation; NER uses the original text |
| Uploaded vectorizers.pkl (206511 features, same as our rebuild) does not match Models.ipynb (172387), so models saved from that run cannot use it | Persons 3, 4, 5 | Open: retrain or send the matching vectorizer |
| Saved SVM, thresholds and label list not received | Persons 4 and 5 | Workaround: rebuilt with build_model.py |
| similarity.py fits its own TF-IDF, not Person 3's vectorizer | Persons 3 and 7 | Open, works for now |
| Similarity needs a row index, not new text | Person 8 | Fixed in main.py: the new report is added as the last row |
""")
print(open("TEST_RESULTS.md").read())
