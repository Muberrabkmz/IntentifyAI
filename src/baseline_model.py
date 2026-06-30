"""
baseline_model.py

TF-IDF + Logistic Regression Baseline
"""

from pathlib import Path
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score
)
from sklearn.model_selection import train_test_split


def load_dataset():

    dataset_path = (
        Path(__file__).resolve().parent.parent
        / "outputs"
        / "train_dataset.csv"
    )

    return pd.read_csv(dataset_path)


def split_dataset(df):

    X = df["text"]

    y = df["label"]

    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )


def build_vectorizer():

    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(

        analyzer="char_wb",

        ngram_range=(3,5),

        sublinear_tf=True,

        lowercase=True,

        max_features=100000,

        min_df=2,

        max_df=0.98
    )


def build_model():

    return LinearSVC(

        C=1.0,

        class_weight="balanced",

        random_state=42
    )


def train():

    print("Dataset okunuyor...")

    df = load_dataset()

    print(df.head())

    X_train, X_valid, y_train, y_valid = split_dataset(df)

    print()

    print("TF-IDF oluşturuluyor...")

    vectorizer = build_vectorizer()

    X_train = vectorizer.fit_transform(X_train)

    X_valid = vectorizer.transform(X_valid)

    print("Model eğitiliyor...")

    model = build_model()
    print("Train Shape :", X_train.shape)
    print("Validation Shape :", X_valid.shape)

    model.fit(X_train, y_train)

    print("Tahmin yapılıyor...")

    pred = model.predict(X_valid)

    print()

    print("=" * 50)

    print("Accuracy")

    print(accuracy_score(y_valid, pred))

    print()

    print("Macro F1")

    print(f1_score(
        y_valid,
        pred,
        average="macro"
    ))

    print()

    print("Classification Report")

    print(classification_report(
        y_valid,
        pred
    ))

    print()

    print("Confusion Matrix")

    print(confusion_matrix(
        y_valid,
        pred
    ))

    model_dir = (
        Path(__file__).resolve().parent.parent
        / "models"
    )

    model_dir.mkdir(
        exist_ok=True
    )

    joblib.dump(
        model,
        model_dir / "baseline_model.pkl"
    )

    joblib.dump(
        vectorizer,
        model_dir / "tfidf_vectorizer.pkl"
    )

    print()

    print("Model kaydedildi.")


if __name__ == "__main__":

    train()