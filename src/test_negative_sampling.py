from negative_sampling import (
    build_train_dataframe,
    build_category_index,
    build_positive_dictionary,
    select_best_negative
)

train, items = build_train_dataframe()

category_index = build_category_index(items)

positive_dictionary = build_positive_dictionary(train)

sample = train.iloc[0]

negative = select_best_negative(
    sample,
    category_index,
    positive_dictionary
)

print("QUERY:")
print(sample["query"])

print("\nPOZİTİF:")
print(sample["title"])

print("\nNEGATİF:")

if negative is None:
    print("Negatif ürün bulunamadı.")
else:
    print(negative["title"])