import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from config import DATA_PATH, RANDOM_SEED, MAX_FEATURES


class TextDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_data():
    df = pd.read_csv(DATA_PATH)

    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("В data/news.csv должны быть столбцы 'text' и 'label'.")

    texts = df["text"].astype(str).values
    labels_unique = sorted(df["label"].unique())
    label2idx = {lbl: i for i, lbl in enumerate(labels_unique)}
    y = df["label"].map(label2idx).values

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        texts, y, test_size=0.15, random_state=RANDOM_SEED, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765,  # 0.15 от общего
        random_state=RANDOM_SEED, stratify=y_train_val
    )

    vectorizer = TfidfVectorizer(
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        lowercase=True
    )
    X_train_vec = vectorizer.fit_transform(X_train)
    X_val_vec = vectorizer.transform(X_val)
    X_test_vec = vectorizer.transform(X_test)

    X_train_arr = X_train_vec.toarray()
    X_val_arr = X_val_vec.toarray()
    X_test_arr = X_test_vec.toarray()

    train_ds = TextDataset(X_train_arr, y_train)
    val_ds = TextDataset(X_val_arr, y_val)
    test_ds = TextDataset(X_test_arr, y_test)

    return train_ds, val_ds, test_ds, vectorizer, labels_unique
