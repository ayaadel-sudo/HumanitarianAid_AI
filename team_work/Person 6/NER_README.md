# HumanitarianAid AI - NER module (Person 6)

## What it does
Extracts locations (GPE/LOC), organizations (ORG) and people (PERSON) from humanitarian/disaster
reports using the pretrained spaCy pipeline `en_core_web_sm` plus a small rule layer (see Design
decisions). It extracts named entities only; it does not classify a report's humanitarian need.

## Files
- `ner.py` - the module (functions below).
- `ner_results.csv` - one row per report, 26,248 rows (train 21,046 + validation 2,573 + test 2,629).
- `ner_examples.csv` - 25 random reports that have at least one entity.
- `top_locations.csv` - the 50 most frequent locations (input for the final summary).
- `ner_review_sample.csv` - 60 random reports used for the manual error review.
- `NER_limitations.md` - limitations note.

## Input and report_id
Input is the `message` column (English text) of the RAW files `train.csv`, `validation.csv`,
`test.csv`, NOT the preprocessed text (lowercasing would hurt entity recognition).
The dataset has no ID column, so `report_id = <split>_<row number starting at 0>` using the row order
of the raw files, e.g. `train_0`, `validation_5`, `test_17`. The preprocessed files have the same
row counts and order, so the same IDs apply to them.

## Usage
    import ner
    ner.extract_entities("We are at Delmas 33, please send Red Cross.")
    # -> locations: ['Delmas'], organizations: ['Red Cross'], persons: []
    results = ner.extract_entities_batch(list_of_texts)   # many reports, keeps order
    df = ner.load_ner_results("ner_results.csv")           # list columns parsed back

`extract_entities` returns a dict with the keys `locations`, `organizations`, `persons` (lists of strings).
Pass `use_gazetteer=False` to use plain spaCy without the rule layer.

## ner_results.csv columns
`report_id, split, message, locations, n_locations, organizations, n_organizations, persons, n_persons`.
The three entity columns are JSON strings; use `ner.load_ner_results()` or `json.loads`.
Please read columns by name, not by position.

## Design decisions
- Original text only. Cleaning is minimal: collapse whitespace, ALL-CAPS text is converted to title
  case, missing/empty text returns empty lists.
- Only GPE/LOC -> locations, ORG -> organizations, PERSON -> persons. Duplicates are removed inside a
  report, a leading "the" is dropped, and an entity already counted as a location is not repeated as
  an organization or person.
- Rule layer: a case-insensitive spaCy EntityRuler with hand-built lists (HAITI_PLACES, OTHER_PLACES,
  KNOWN_ORGS) and an ignore list (storm names, "God", "jerry cans", etc.). These lists were built after
  inspecting the most frequent outputs, so they are tuned to this dataset; extend them for other data.

## Results (final run on all reports)
- Reports with at least one location: 33.8%, organization: 26.3%, person: 11.5%.
- On a random sample of 3,000 reports, reports with at least one location: 28.6% with plain spaCy
  vs 35.0% with spaCy + rule layer.
- Manual review of 60 random reports (indicative only, small sample): locations 28 of 30 correct,
  organizations 8 of 17 correct, persons 2 of 5 correct.

## Reliability for the final summary
Locations are the most reliable output and should drive the location summary. Organizations are
usable with care. Persons are weak and should not be used for decisions. Details in `NER_limitations.md`.

## Requirements
spaCy 3.8.21, model en_core_web_sm 3.8.0, pandas 2.2.3.

    pip install spacy pandas
    python -m spacy download en_core_web_sm
