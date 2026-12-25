# NLP Project - Feature Extraction

This part covers **feature extraction only**. It turns the preprocessed text into
numeric matrices that the modelling stage can train on.

## Methods
1. **Bag of Words - Unigrams** (`CountVectorizer`, `ngram_range=(1, 1)`)
   Single words, counted.
2. **TF-IDF - Unigrams + Bigrams** (`TfidfVectorizer`, `ngram_range=(1, 2)`)
   Single words and two-word combinations, weighted by how informative each term is.

Text column used: `processed_text`.
Target columns: `related` ... `direct_report`.

## Output structure
```
feature_extraction_output/
  features/
    bow_unigrams/
      train.npz
      validation.npz
      test.npz
    tfidf_unigrams_bigrams/
      train.npz
      validation.npz
      test.npz
  vectorizers/
    vectorizers.pkl        both fitted vectorizers in one file
  labels/
    train_labels.csv
    validation_labels.csv
    test_labels.csv
  reports/
    feature_comparison.csv  shapes, vocabulary size, sparsity
```

## How to load the features
```python
import joblib
import pandas as pd
from scipy.sparse import load_npz

vecs = joblib.load('vectorizers/vectorizers.pkl')
bow = vecs['bow_unigrams']            # or vecs['tfidf_unigrams_bigrams']

X_train = load_npz('features/bow_unigrams/train.npz')
y_train = pd.read_csv('labels/train_labels.csv')

# Any new text must go through the same fitted vectorizer
X_new = bow.transform(new_texts)
```

## Notes for the modelling stage
- Both vectorizers are fitted on the **training set only**, then applied to validation
  and test. Do not refit them on validation or test.
- **Row order matters.** Every matrix keeps the exact row order of its CSV, and the
  label files are in that same order. Never shuffle features and labels separately.
- The matrices are scipy sparse `.npz` files, not CSV. They are mostly zeros, so sparse
  storage keeps them small. Load them with `load_npz`, not `np.load`.
- The labels are multi-label (several target columns), so use a multi-label setup.
- Vocabulary size and sparsity for each method are in `reports/feature_comparison.csv`.
