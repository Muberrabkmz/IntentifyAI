"""
transformer_model.py

MiniLM tabanlı ilk baseline model.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer

from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ---------------------------------------------------
# Dataset
# ---------------------------------------------------

print("Dataset okunuyor...")

dataset_path = (
    Path(__file__).resolve().parent.parent
    / "outputs"
    / "train_dataset.csv"
)

dataset = pd.read_csv(dataset_path)
dataset = dataset.head(2000)

print(dataset.head())


# ---------------------------------------------------
# MiniLM
# ---------------------------------------------------

print("\nMiniLM yükleniyor...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Model hazır.")
# ---------------------------------------------------
# Embedding oluşturma
# ---------------------------------------------------

print("\nQuery embedding oluşturuluyor...")

query_embeddings = model.encode(
    dataset["query"].tolist(),
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("Query embedding shape:", query_embeddings.shape)


print("\nProduct embedding oluşturuluyor...")

product_embeddings = model.encode(
    dataset["full_text"].tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("Product embedding shape:", product_embeddings.shape)
# ---------------------------------------------------
# Feature oluşturma
# ---------------------------------------------------

print("\nFeature matrisi oluşturuluyor...")

X = np.hstack([
    query_embeddings,
    product_embeddings
])

y = dataset["label"].values

print("Feature Shape:", X.shape)


# ---------------------------------------------------
# Train / Test Split
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ---------------------------------------------------
# Model Eğitimi
# ---------------------------------------------------

print("\nLinearSVC eğitiliyor...")

clf = LinearSVC(
    random_state=42
)

clf.fit(X_train, y_train)


# ---------------------------------------------------
# Tahmin
# ---------------------------------------------------

print("Tahmin yapılıyor...")

pred = clf.predict(X_test)


# ---------------------------------------------------
# Sonuçlar
# ---------------------------------------------------

print("\n" + "=" * 60)

print("Accuracy")
print(accuracy_score(y_test, pred))

print("\nMacro F1")
print(f1_score(y_test, pred, average="macro"))

print("\nClassification Report")
print(classification_report(y_test, pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, pred))


# ---------------------------------------------------
# Model Kaydet
# ---------------------------------------------------

models_dir = (
    Path(__file__).resolve().parent.parent
    / "models"
)

models_dir.mkdir(
    exist_ok=True
)

joblib.dump(
    clf,
    models_dir / "minilm_linear_svc.pkl"
)

print("\nModel kaydedildi.")
