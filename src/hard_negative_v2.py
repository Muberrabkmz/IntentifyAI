import random
import re
import pandas as pd

from preprocessing import load_data


def tokenize_title(title):
    if pd.isna(title):
        return set()

    title = title.lower()

    words = re.findall(r"\w+", title)

    return set(words)


def common_word_score(title1, title2):

    words1 = tokenize_title(title1)
    words2 = tokenize_title(title2)

    return len(words1 & words2)


def easy_negative(positive_row, items):

    different_category = items[
        items["category"] != positive_row["category"]
    ]

    if len(different_category) == 0:
        return None

    return different_category.sample(1).iloc[0]


def medium_negative(positive_row, items):

    same_category = items[
        (items["category"] == positive_row["category"]) &
        (items["item_id"] != positive_row["item_id"])
    ]

    if len(same_category) == 0:
        return None

    return same_category.sample(1).iloc[0]


def hard_negative(positive_row, items):
    """
    Aynı kategoride,
    başlığı en çok benzeyen
    ama farklı ürünü seçer.
    """

    candidates = items[
        (items["category"] == positive_row["category"]) &
        (items["item_id"] != positive_row["item_id"])
    ]

    if len(candidates) == 0:
        return None

    best_candidate = None
    best_score = -1

    positive_title = positive_row["title"]

    for _, candidate in candidates.iterrows():

        score = common_word_score(
            positive_title,
            candidate["title"]
        )

        if score > best_score:

            best_score = score

            best_candidate = candidate

    return best_candidate


if __name__ == "__main__":

    items, terms, pairs = load_data()

    positive = items.iloc[0]

    easy = easy_negative(
        positive,
        items
    )

    medium = medium_negative(
        positive,
        items
    )

    hard = hard_negative(
        positive,
        items
    )

    print("=" * 60)
    print("POZİTİF")
    print(positive["title"])
    print(positive["category"])

    print("\n" + "=" * 60)
    print("EASY NEGATIVE")
    print(easy["title"])
    print(easy["category"])

    print("\n" + "=" * 60)
    print("MEDIUM NEGATIVE")
    print(medium["title"])
    print(medium["category"])

    print("\n" + "=" * 60)
    print("HARD NEGATIVE")
    print(hard["title"])
    print(hard["category"])

    print("\nOrtak Kelime Sayısı :",
          common_word_score(
              positive["title"],
              hard["title"]
          ))