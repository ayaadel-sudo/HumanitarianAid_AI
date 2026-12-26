"""Rebuild the selected SVM with a vectorizer fitted in the same run.

Run: python build_model.py
The dataset resolver accepts CSVs in the repository root or team_work/person_1_dataset/.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (f1_score, precision_recall_curve, precision_score,\n                             recall_score, hamming_loss)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from main import MODELS, clean, resolve_data_file


def load(name):
    df = pd.read_csv(resolve_data_file(name), low_memory=False)
    labels = df.loc[:, "related":"direct_report"].fillna(0).clip(0, 1).astype(int)
    return df["message"].fillna("").map(clean), labels


x_train, y_train = load("train.csv")
x_val, y_val = load("validation.csv")
labels = [c for c in y_train.columns if y_train[c].nunique() > 1]
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
train_matrix = vectorizer.fit_transform(x_train)
model = OneVsRestClassifier(
    LinearSVC(C=0.5, class_weight="balanced", random_state=42, max_iter=5000))
model.fit(train_matrix, y_train[labels].values)

scores = model.decision_function(vectorizer.transform(x_val))
thresholds = []
for j, label in enumerate(labels):
    truth = y_val[label].values
    threshold = 0.0
    if truth.sum():
        precision, recall, candidates = precision_recall_curve(truth, scores[:, j])
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        threshold = float(candidates[int(np.argmax(f1))])
    thresholds.append(threshold)

MODELS.mkdir(exist_ok=True)
joblib.dump(vectorizer, MODELS / "vectorizer.joblib", compress=3)
joblib.dump(model, MODELS / "classifier.joblib", compress=3)
(MODELS / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
(MODELS / "thresholds.json").write_text(json.dumps(thresholds), encoding="utf-8")

x_test, y_test = load("test.csv")
predicted = model.decision_function(vectorizer.transform(x_test)) >= np.array(thresholds)
y_true = y_test[labels].values
print("Labels:", len(labels), "| Features:", train_matrix.shape[1])
print("Test Macro-F1:", round(f1_score(y_true, predicted, average="macro", zero_division=0), 4))
print("Test Weighted-F1:", round(f1_score(y_true, predicted, average="weighted", zero_division=0), 4))
print("Test Micro-F1:", round(f1_score(y_true, predicted, average="micro", zero_division=0), 4))
print("Test Macro Precision:", round(precision_score(y_true, predicted, average="macro", zero_division=0), 4))
print("Test Macro Recall:", round(recall_score(y_true, predicted, average="macro", zero_division=0), 4))
print("Test Hamming Loss:", round(hamming_loss(y_true, predicted), 4))
