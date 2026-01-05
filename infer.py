import sys
from pathlib import Path

import numpy as np
import torch
import joblib

from config import MODEL_PATH, VECTORIZER_PATH
from model import TopicMLP


def check_artifacts_or_exit():
    model_path = Path(MODEL_PATH)
    vec_path = Path(VECTORIZER_PATH)

    if not model_path.exists() or not vec_path.exists():
        print("Модели не найдены в папке models.")
        print(f"Ожидается файл: {model_path}")
        print(f"Ожидается файл: {vec_path}")
        print("Запустите обучение: python train.py")
        sys.exit(1)


def load_model_and_vectorizer():
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    vectorizer = joblib.load(VECTORIZER_PATH)

    input_dim = checkpoint["input_dim"]
    num_classes = checkpoint["num_classes"]
    labels = checkpoint["labels"]

    model = TopicMLP(input_dim=input_dim, num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vectorizer, labels


def predict(texts):
    if isinstance(texts, str):
        texts = [texts]

    model, vectorizer, labels = load_model_and_vectorizer()

    X_vec = vectorizer.transform(texts).toarray().astype(np.float32)
    X_tensor = torch.from_numpy(X_vec)

    with torch.no_grad():
        logits = model(X_tensor)
        probs = torch.softmax(logits, dim=1).numpy()
        pred_indices = probs.argmax(axis=1)

    results = []
    for i, txt in enumerate(texts):
        label = labels[pred_indices[i]]
        conf = float(probs[i, pred_indices[i]])
        results.append((txt, label, conf))

    return results


if __name__ == "__main__":
    check_artifacts_or_exit()

    print("Введите текст (пустая строка — выход):")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not line:
            break

        text, label, conf = predict(line)[0]
        print(f"Тема: {label} (уверенность {conf:.2f})")
