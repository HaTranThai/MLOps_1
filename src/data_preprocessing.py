import os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DATA_PATH = "data/raw/data.csv"
PROCESSED_DIR = "data/processed"


def preprocess_data():
    df = pd.read_csv(RAW_DATA_PATH)

    df = df.dropna()

    train_df, test_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df["target"]
    )

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    train_df.to_csv(f"{PROCESSED_DIR}/train.csv", index=False)
    test_df.to_csv(f"{PROCESSED_DIR}/test.csv", index=False)

    print("Preprocessing completed.")
    print(f"Train shape: {train_df.shape}")
    print(f"Test shape: {test_df.shape}")


if __name__ == "__main__":
    preprocess_data()