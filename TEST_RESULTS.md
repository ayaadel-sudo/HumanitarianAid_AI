# End-to-end test results

Classifier loaded: yes

| Test | Input | Expected | Result |
|---|---|---|---|
| Normal report | Delmas 33 request | Delmas, Port-au-Prince, Red Cross, 3 similar | PASS |
| All capitals | HELP US IN JACMEL | Jacmel found | PASS |
| No location | Thank you very much | No locations | PASS |
| Symbols only | !!! ??? ... | No similar reports, no crash | PASS |
| Empty report | '' | Clear error message | PASS |
| Spaces only | '   ' | Clear error message | PASS |
| Categories | We need drinking water and food | water and food predicted | PASS |
| Location summary | 3 short reports | Jacmel = 2 | PASS |
| Preprocessing keeps 'need' | we need water | 'need' stays | FAIL |

## Integration bugs and fixes

| Bug | Owner | Status / fix |
|---|---|---|
| "need" is cleaned to "ne" (the "ed" ending is removed) | Person 2 | Open |
| "Delmas" is cleaned to "delma" | Person 2 | Open |
| Uploaded vectorizers.pkl (206511 features, same as our rebuild) does not match Models.ipynb (172387), so models saved from that run cannot use it | Persons 3, 4, 5 | Open: retrain or send the matching vectorizer |
| Saved SVM, thresholds and label list not received | Persons 4 and 5 | Workaround: rebuilt with build_model.py |
| similarity.py fits its own TF-IDF, not Person 3's vectorizer | Persons 3 and 7 | Open, works for now |
| Similarity needs a row index, not new text | Person 8 | Fixed in main.py: the new report is added as the last row |
