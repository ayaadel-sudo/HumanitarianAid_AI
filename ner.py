"""
ner.py - Named Entity Recognition module (HumanitarianAid AI, Person 6)

Input : report text (the ORIGINAL `message` text, NOT the preprocessed text).
Output: dict with three lists -> locations (GPE/LOC), organizations (ORG), persons (PERSON).

Usage:
    import ner
    ner.extract_entities("We are at Delmas 33, please send Red Cross.")
    ner.extract_entities_batch(list_of_texts)      # faster for many reports
    df = ner.load_ner_results("ner_results.csv")   # list columns parsed back
"""
import json
import re

import pandas as pd
import spacy

MODEL_NAME = "en_core_web_sm"
LOCATION_LABELS = {"GPE", "LOC"}
ORG_LABELS = {"ORG"}
PERSON_LABELS = {"PERSON"}

# Hand-built place list (extra rule layer on top of spaCy). Extend if you find missed places.
HAITI_PLACES = [
    "Haiti", "Port-au-Prince", "Delmas", "Petionville", "Petion-Ville", "Carrefour",
    "Leogane", "Gressier", "Jacmel", "Tabarre", "Cite Soleil", "Croix-des-Bouquets",
    "Croix des Bouquets", "Fontamara", "Thomassin", "Kenscoff", "Cap-Haitien",
    "Cap Haitien", "Gonaives", "Les Cayes", "Jeremie", "Petit-Goave", "Petit Goave",
    "Grand-Goave", "Grand Goave", "Martissant", "Bel Air", "Canape Vert", "Pacot",
    "Turgeau", "Bourdon", "Mirebalais", "Hinche", "Miragoane", "Saint-Marc",
]
# Places that spaCy often mislabels as PERSON/ORG in this multi-disaster dataset.
OTHER_PLACES = [
    "Pakistan", "Afghanistan", "Chile", "Santiago", "Concepcion", "Java", "Mali",
    "Malawi", "Niger", "Somalia", "Ethiopia", "Kenya", "Myanmar", "Indonesia",
    "Bangladesh", "India", "China", "Japan", "Sudan", "South Sudan", "Nigeria",
    "Syria", "Philippines", "Nepal", "Cuba", "Dominican Republic", "New York",
    "New Jersey", "Africa", "Sahel", "Goma", "Gao", "Banda Aceh", "Sri Lanka", "Orissa", "Fukushima", "Medan", "La Gonave", "Trincomalee", "Rajanpur", "Cap Haitian", "Cap-Haitian", "Santo Domingo",
]
# Groups that spaCy sometimes labels as PERSON.
KNOWN_ORGS = ["Boko Haram", "Taliban", "Digicel", "TEPCO", "ADRA", "Ansar Dine", "Al-Shabab", "Twitter"]

# Not people / organizations / places in our sense (storm names, religious words, objects).
IGNORE_ENTITIES = {
    "sandy", "hurricane sandy", "hurricanesandy", "frankenstorm",
    "god", "jesus", "rice", "cyclone nargis", "shelter", "jobs", "irene", "millet", "jerry can", "jerry cans", "mosquito", "mosquitoes",
}

_NLP_CACHE = {}
_WS = re.compile(r"\s+")
_LEADING_THE = re.compile(r"^the\s+", re.IGNORECASE)


def get_nlp(use_gazetteer=True, model=MODEL_NAME):
    """Load (and cache) the spaCy pipeline. Only NER is needed, so other parts are disabled."""
    key = (model, use_gazetteer)
    if key not in _NLP_CACHE:
        try:
            nlp = spacy.load(model, disable=["tagger", "parser", "attribute_ruler", "lemmatizer"])
        except OSError as exc:
            raise RuntimeError("spaCy model is missing. Install it with: python -m spacy download " + model) from exc
        if use_gazetteer:
            ruler = nlp.add_pipe("entity_ruler", before="ner",
                                 config={"phrase_matcher_attr": "LOWER"})
            patterns = [{"label": "GPE", "pattern": p} for p in HAITI_PLACES + OTHER_PLACES]
            patterns += [{"label": "ORG", "pattern": p} for p in KNOWN_ORGS]
            ruler.add_patterns(patterns)
        _NLP_CACHE[key] = nlp
    return _NLP_CACHE[key]


def clean_for_ner(text):
    """Minimal, safe cleaning. Keeps capitalization and punctuation that NER needs."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = _WS.sub(" ", str(text)).strip()
    if len(text) > 3 and text.isupper():   # ALL-CAPS messages confuse the NER model
        text = text.title()
    return text


def _normalize(ent_text):
    t = ent_text.strip(" \t\n.,;:!?()[]{}\"'-")
    t = _LEADING_THE.sub("", t)
    return t


def _doc_to_dict(doc):
    out = {"locations": [], "organizations": [], "persons": []}
    seen = {k: set() for k in out}
    for ent in doc.ents:
        if ent.label_ in LOCATION_LABELS:
            key = "locations"
        elif ent.label_ in ORG_LABELS:
            key = "organizations"
        elif ent.label_ in PERSON_LABELS:
            key = "persons"
        else:
            continue
        t = _normalize(ent.text)
        low = t.lower()
        if len(t) < 2 or t.isdigit() or low in IGNORE_ENTITIES:
            continue
        if key == "locations" and t in {"Us", "us"}:   # the pronoun "us", not the country
            continue
        if low not in seen[key]:                       # de-duplicate, keep first spelling
            seen[key].add(low)
            out[key].append(t)
    # an entity already counted as a location is not also an organization/person
    loc_set = {l.lower() for l in out["locations"]}
    for k in ("organizations", "persons"):
        out[k] = [e for e in out[k] if e.lower() not in loc_set]
    return out


def extract_entities(text, use_gazetteer=True):
    """Entities of one report -> {'locations': [...], 'organizations': [...], 'persons': [...]}."""
    cleaned = clean_for_ner(text)
    if not cleaned:
        return {"locations": [], "organizations": [], "persons": []}
    return _doc_to_dict(get_nlp(use_gazetteer)(cleaned))


def extract_entities_batch(texts, use_gazetteer=True, batch_size=256):
    """Same as extract_entities but for many reports (much faster). Keeps input order."""
    nlp = get_nlp(use_gazetteer)
    cleaned = [clean_for_ner(t) for t in texts]
    return [_doc_to_dict(d) for d in nlp.pipe(cleaned, batch_size=batch_size)]


def load_ner_results(path="ner_results.csv"):
    """Read ner_results.csv and turn the JSON columns back into Python lists."""
    df = pd.read_csv(path, keep_default_na=False)
    for col in ["locations", "organizations", "persons"]:
        df[col] = df[col].apply(json.loads)
    return df
