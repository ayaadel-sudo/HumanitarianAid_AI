import re
import json
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

STOP_WORDS = set(ENGLISH_STOP_WORDS) - {"no", "not", "nor", "never"}
STEMMER = PorterStemmer()

def clean_text(text):
    """Lowercase text and remove URLs, email addresses, HTML tags and irrelevant symbols."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text):
    """Extract word and numeric tokens; keep contractions as one token."""
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+", text)

def remove_stopwords(tokens):
    return [token for token in tokens if token not in STOP_WORDS]

def stem_tokens(tokens):
    """Porter stemming baseline for comparison."""
    return [STEMMER.stem(token) for token in tokens]

def lemmatize_token_fallback(token):
    """
    Conservative rule-based fallback.
    For full WordNet lemmatization, install/download the NLTK wordnet corpus.
    This fallback avoids a runtime corpus download and handles common inflections.
    """
    irregular = {
        "children": "child", "men": "man", "women": "woman",
        "people": "person", "mice": "mouse", "geese": "goose",
        "teeth": "tooth", "feet": "foot", "was": "be", "were": "be",
        "is": "be", "are": "be", "am": "be", "has": "have",
        "had": "have", "does": "do", "did": "do"
    }
    if token in irregular:
        return irregular[token]
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("ves"):
        return token[:-3] + "f"
    if len(token) > 4 and token.endswith("ing"):
        base = token[:-3]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if len(token) > 3 and token.endswith("ed") and not token.endswith("eed"):
        base = token[:-2]
        if len(base) > 2 and base[-1] == base[-2]:
            base = base[:-1]
        if base.endswith("i"):
            base = base[:-1] + "y"
        return base
    if len(token) > 3 and token.endswith("es"):
        if token.endswith(("ches", "shes", "xes", "zes", "sses")):
            return token[:-2]
        return token[:-1]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token

def lemmatize_tokens(tokens):
    """Use a safe local fallback so the pipeline does not depend on downloaded corpora."""
    return [lemmatize_token_fallback(token) for token in tokens]

def preprocess_text(text):
    """Return all intermediate and final representations for one message."""
    cleaned = clean_text(text)
    all_tokens = tokenize(cleaned)
    filtered_tokens = remove_stopwords(all_tokens)
    stemmed = stem_tokens(filtered_tokens)
    lemmatized = lemmatize_tokens(filtered_tokens)
    return {
        "message_clean": cleaned,
        "message_tokens": json.dumps(filtered_tokens, ensure_ascii=False),
        "message_stemmed": " ".join(stemmed),
        "message_lemmatized": " ".join(lemmatized),
        "processed_text": " ".join(lemmatized)
    }

def preprocess_dataframe(dataframe, text_column="message"):
    """Preserve all original columns and append preprocessing columns."""
    if text_column not in dataframe.columns:
        raise ValueError(f"Text column '{text_column}' was not found.")
    result = dataframe.copy()
    transformed = result[text_column].apply(preprocess_text)
    new_columns = pd.DataFrame(transformed.tolist(), index=result.index)
    for column in new_columns.columns:
        result[column] = new_columns[column]
    return result
