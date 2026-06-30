"""
dataset_builder.py

Pozitif ve negatif örnekleri birleştirerek
model eğitimi için veri seti oluşturur.
"""

from pathlib import Path
import pandas as pd

from preprocessing import (
    load_data,
    build_full_text,
    preprocess_terms
)

from negative_sampling import (
    build_category_index,
    build_positive_dictionary,
    select_best_negative
)


def build_dataset(sample_size=None):
    """
    Eğitim veri setini oluşturur.

    sample_size=None -> tüm veriyi kullanır.
    """

    print("Veriler okunuyor...")

    items, terms, pairs = load_data()

    print("Metinler hazırlanıyor...")

    items = build_full_text(items)
    terms = preprocess_terms(terms)

    print("Train DataFrame oluşturuluyor...")

    train = pairs.merge(
        terms,
        on="term_id",
        how="left"
    )

    train = train.merge(
        items,
        on="item_id",
        how="left"
    )

    print("Kategori indeksleri hazırlanıyor...")

    category_index = build_category_index(items)

    print("Pozitif sözlük hazırlanıyor...")

    positive_dictionary = build_positive_dictionary(train)

    dataset = []

    if sample_size is None:
        iterator = train.iterrows()
        total = len(train)
    else:
        iterator = train.head(sample_size).iterrows()
        total = min(sample_size, len(train))

    print(f"{total} örnek işlenecek...")

    for _, row in iterator:

        # -----------------------
        # Pozitif örnek
        # -----------------------
        dataset.append({
            "query": row["query"],
            "full_text": row["full_text"],
            "text": row["query"] + " [SEP] " + row["full_text"],
            "label": 1
        })

        # -----------------------
        # Negatif örnek
        # -----------------------
        negative = select_best_negative(
            row,
            category_index,
            positive_dictionary
        )

        if negative is None:
            continue

        dataset.append({
            "query": row["query"],
            "full_text": negative["full_text"],
            "text": row["query"] + " [SEP] " + negative["full_text"],
            "label": 0
        })

    dataset = pd.DataFrame(dataset)

    return dataset


def save_dataset(dataset):
    """
    Dataset'i outputs klasörüne kaydeder.
    """

    output_dir = Path(__file__).resolve().parent.parent / "outputs"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / "train_dataset.csv"

    dataset.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nDataset kaydedildi:\n{output_path}")


if __name__ == "__main__":

    # İlk deneme için 10.000 örnek
    dataset = build_dataset(sample_size=10000)

    print("\nİlk 5 satır:\n")
    print(dataset.head())

    print("\nLabel dağılımı:\n")
    print(dataset["label"].value_counts())

    save_dataset(dataset)