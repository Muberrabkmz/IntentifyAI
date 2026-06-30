"""
preprocessing.py

Veri okuma, metin temizleme ve full_text oluşturma işlemleri.
"""

from pathlib import Path
import re
import pandas as pd


def load_data():
    """
    CSV dosyalarını okur.
    """

    base_path = Path(__file__).resolve().parent.parent

    items = pd.read_csv(base_path / "data/raw/items.csv")
    terms = pd.read_csv(base_path / "data/raw/terms.csv")
    pairs = pd.read_csv(base_path / "data/raw/training_pairs.csv")

    return items, terms, pairs


def clean_text(text):
    """
    Metni temizler.
    """

    if pd.isna(text):
        return ""

    text = str(text).lower()

    text = re.sub(r"\s+", " ", text)

    text = text.strip()

    return text


def build_full_text(items):
    """
    Ürün bilgilerini tek metinde birleştirir.
    """

    items["full_text"] = (
        items["title"].fillna("") + " " +
        items["brand"].fillna("") + " " +
        items["category"].fillna("") + " " +
        items["gender"].fillna("") + " " +
        items["age_group"].fillna("") + " " +
        items["attributes"].fillna("")
    )

    items["full_text"] = items["full_text"].apply(clean_text)

    return items


def preprocess_terms(terms):
    """
    Arama sorgularını temizler.
    """

    terms["query"] = terms["query"].apply(clean_text)

    return terms