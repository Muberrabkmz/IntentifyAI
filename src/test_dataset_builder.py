from dataset_builder import build_dataset

dataset = build_dataset(sample_size=10000)

print(dataset.head())

print()

print(dataset["label"].value_counts())
dataset.to_csv("../outputs/train_dataset.csv", index=False)