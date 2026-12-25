import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def compute_tfidf_similarity(df, text_column, query_index, top_n=5):
    """
    حساب التشابه باستخدام TF-IDF واستخراج أفضل التقارير المشابهة
    """
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform(df[text_column].fillna(''))

    # حساب التشابه للتقرير المختار مع بقية التقارير
    query_vector = tfidf_matrix[query_index]
    similarity_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()

    # ترتيب النتائج واستبعاد التقرير نفسه
    similar_indices = similarity_scores.argsort()[::-1]
    similar_indices = [idx for idx in similar_indices if idx != query_index]

    results = []
    for idx in similar_indices[:top_n]:
        results.append({
            'index': idx,
            'text': df.iloc[idx][text_column],
            'score': similarity_scores[idx]
        })
    return results
