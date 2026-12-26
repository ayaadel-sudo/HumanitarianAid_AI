"""TF-IDF cosine similarity helpers with a reusable fitted corpus index."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfSimilarityIndex:
    """Fit the corpus once; transform each incoming query without refitting."""
    def __init__(self, texts):
        self.texts = ["" if text is None else str(text) for text in texts]
        self.vectorizer = TfidfVectorizer(stop_words="english")
        try:
            self.matrix = self.vectorizer.fit_transform(self.texts)
        except ValueError:
            self.matrix = None

    def query(self, text, top_n=5):
        text = "" if text is None else str(text)
        if not text.strip() or not self.texts or self.matrix is None or self.matrix.shape[1] == 0:
            return []
        vector = self.vectorizer.transform([text])
        if vector.nnz == 0:
            return []
        scores = cosine_similarity(vector, self.matrix).ravel()
        order = np.argsort(scores)[::-1][:max(0, top_n)]
        return [
            {"index": int(i), "text": self.texts[int(i)], "score": float(scores[int(i)])}
            for i in order if scores[int(i)] > 0
        ]


def compute_tfidf_similarity(df, text_column, query_index, top_n=5):
    """Backward-compatible row-index API used by earlier project notebooks."""
    texts = df[text_column].fillna("").astype(str).tolist()
    if query_index < 0 or query_index >= len(texts):
        raise IndexError("query_index is outside the dataframe")
    query = texts.pop(query_index)
    return TfidfSimilarityIndex(texts).query(query, top_n=top_n)
