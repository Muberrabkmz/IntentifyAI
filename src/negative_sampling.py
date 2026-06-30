"""
negative_sampling.py

Hard Negative Sampling işlemleri
"""

import random
import pandas as pd

from preprocessing import (
    load_data,
    build_full_text,
    preprocess_terms
)


def build_train_dataframe():
    """
    Eğitim tablosunu oluşturur.
    """

    items, terms, pairs = load_data()

    items = build_full_text(items)
    terms = preprocess_terms(terms)

    train = pairs.merge(terms, on="term_id")
    train = train.merge(items, on="item_id")

    return train, items


def build_category_index(items):
    """
    Her kategori için ürün listesini oluşturur.
    """

    return {
        category: group
        for category, group in items.groupby("category")
    }


def build_positive_dictionary(train):
    """
    Her sorgunun pozitif ürünlerini tutar.
    """

    return (
        train.groupby("query")["item_id"]
        .apply(set)
        .to_dict()
    )


def score_candidate(positive, candidate):
    """
    Aday ürüne puan verir.
    """

    score = 0

    if positive["brand"] != candidate["brand"]:
        score += 20

    if positive["gender"] == candidate["gender"]:
        score += 15

    if positive["age_group"] == candidate["age_group"]:
        score += 10

    return score


def select_best_negative(row,
                         category_index,
                         positive_dictionary,
                         sample_size=50):
    """
    Aynı kategoriden en uygun negatif ürünü seçer.
    """

    category = row["category"]

    if category not in category_index:
        return None

    candidates = category_index[category]

    positives = positive_dictionary[row["query"]]

    candidates = candidates[
        ~candidates["item_id"].isin(positives)
    ]

    if len(candidates) == 0:
        return None

    if len(candidates) > sample_size:
        candidates = candidates.sample(
            sample_size,
            random_state=42
        )

    best_candidate = None
    best_score = -1

    for _, candidate in candidates.iterrows():

        score = score_candidate(row, candidate)

        if score > best_score:
            best_score = score
            best_candidate = candidate

    return best_candidate