"""
cross_encoder_train.py

CrossEncoder Fine-Tuning
"""

from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split

from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers import InputExample
from sentence_transformers.cross_encoder.evaluation import (
    CEBinaryClassificationEvaluator,
)

from torch.utils.data import DataLoader


print("=" * 60)
print("CrossEncoder Training")
print("=" * 60)

# --------------------------------------------------
# Dataset
# --------------------------------------------------

dataset_path = (
    Path(__file__).resolve().parent.parent
    / "outputs"
    / "train_dataset.csv"
)

print("\nDataset okunuyor...")

dataset = pd.read_csv(dataset_path)

print(dataset.head())

print("\nToplam örnek:", len(dataset))

# --------------------------------------------------
# Train / Validation
# --------------------------------------------------

train_df, valid_df = train_test_split(
    dataset,
    test_size=0.20,
    random_state=42,
    stratify=dataset["label"]
)

print("\nTrain:", len(train_df))
print("Validation:", len(valid_df))

# --------------------------------------------------
# CrossEncoder
# --------------------------------------------------

print("\nModel yükleniyor...")

model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    num_labels=1
)

print("\nModel hazır.")

# --------------------------------------------------
# InputExample Oluşturma
# --------------------------------------------------

def create_examples(df):

    examples = []

    for _, row in df.iterrows():

        examples.append(
            InputExample(
                texts=[
                    row["query"],
                    row["full_text"]
                ],
                label=float(row["label"])
            )
        )

    return examples


print("\nInputExample oluşturuluyor...")

train_examples = create_examples(train_df)
valid_examples = create_examples(valid_df)

print("Train Examples :", len(train_examples))
print("Validation Examples :", len(valid_examples))

# --------------------------------------------------
# DataLoader
# --------------------------------------------------

print("\nDataLoader hazırlanıyor...")

train_dataloader = DataLoader(
    train_examples,
    shuffle=True,
    batch_size=64
)

print("Batch sayısı:", len(train_dataloader))

# --------------------------------------------------
# Warmup
# --------------------------------------------------

epochs = 1

warmup_steps = int(
    len(train_dataloader)
    * epochs
    * 0.1
)

print("Warmup Steps:", warmup_steps)

# --------------------------------------------------
# Evaluator
# --------------------------------------------------

print("\nEvaluator hazırlanıyor...")

evaluator = CEBinaryClassificationEvaluator.from_input_examples(
    valid_examples,
    name="validation"
)

print("Evaluator hazır.")

# --------------------------------------------------
# Model Kayıt Klasörü
# --------------------------------------------------

output_path = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "cross_encoder"
)

output_path.mkdir(parents=True, exist_ok=True)

print("Model kayıt klasörü:", output_path)
# --------------------------------------------------
# Training
# --------------------------------------------------

print("\nTraining başlıyor...")

model.fit(
    train_dataloader=train_dataloader,
    evaluator=evaluator,
    epochs=epochs,
    warmup_steps=warmup_steps,
    output_path=str(output_path),
    show_progress_bar=True
)

print("\nEğitim tamamlandı!")
print("Model kaydedildi:", output_path)