import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

def compute_embeddings_similarity(df, text_column, query_index, model_name='all-MiniLM-L6-v2', top_n=5):
    """
    حساب التشابه باستخدام Pretrained Sentence Embeddings
    """
    model = SentenceTransformer(model_name)
    sentences = df[text_column].fillna('').tolist()
    
    # استخراج المتجهات
    embeddings = model.encode(sentences, show_progress_bar=False)
    
    # حساب التشابه جيب التمام
    query_embedding = embeddings[query_index].reshape(1, -1)
    similarity_scores = cosine_similarity(query_embedding, embeddings).flatten()
    
    similar_indices = similarity_scores.argsort()[::-1]
    similar_indices = [idx for idx in similar_indices if idx != query_index]
    
    results = []
    for idx in similar_indices[:top_n]:
        results.append({
            'index': idx,
            'text': df.iloc[idx][text_column],
            'score': similarity_scores[idx]
        })
    return results, embeddings
