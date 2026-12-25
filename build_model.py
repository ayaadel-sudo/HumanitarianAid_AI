"""Rebuild the team's selected model (SVM) with the settings in Models.ipynb.
Run once: python build_model.py   (needs train.csv and validation.csv)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from main import HERE, MODELS, clean


def load(name):
    df = pd.read_csv(HERE / name, low_memory=False)
    labels = df.loc[:, "related":"direct_report"].fillna(0).clip(0, 1).astype(int)
    return df["message"].map(clean), labels


x_train, y_train = load("train.csv")
x_val, y_val = load("validation.csv")
labels = [c for c in y_train.columns if y_train[c].nunique() > 1]
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
train_matrix = vectorizer.fit_transform(x_train)
model = OneVsRestClassifier(
    LinearSVC(C=0.5, class_weight="balanced", random_state=42, max_iter=5000))
model.fit(train_matrix, y_train[labels].values)

# one threshold per label, chosen on the validation set
scores = model.decision_function(vectorizer.transform(x_val))
thresholds = []
for j, label in enumerate(labels):
    truth, threshold = y_val[label].values, 0.0
    if truth.sum():
        p, r, t = precision_recall_curve(truth, scores[:, j])
        f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
        threshold = float(t[int(np.argmax(f1))])
    thresholds.append(threshold)

MODELS.mkdir(exist_ok=True)
joblib.dump(vectorizer, MODELS / "vectorizer.joblib", compress=3)
joblib.dump(model, MODELS / "classifier.joblib", compress=3)
(MODELS / "labels.json").write_text(json.dumps(labels))
(MODELS / "thresholds.json").write_text(json.dumps(thresholds))

x_test, y_test = load("test.csv")
predicted = model.decision_function(vectorizer.transform(x_test)) >= np.array(thresholds)
print("Labels:", len(labels), "| Features:", train_matrix.shape[1])
print("Test Macro-F1:", round(f1_score(y_test[labels].values, predicted,
                                       average="macro", zero_division=0), 4))
