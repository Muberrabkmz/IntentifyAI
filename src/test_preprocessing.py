from preprocessing import (
    load_data,
    build_full_text,
    preprocess_terms
)

items, terms, pairs = load_data()

items = build_full_text(items)
terms = preprocess_terms(terms)

print(items[["item_id", "full_text"]].head())

print()

print(terms.head())