import random
import sys
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from config import (
    DATA_PATH,
    MODEL_DIR,
    MODEL_PATH,
    VECTORIZER_PATH,
    BATCH_SIZE,
    EPOCHS,
    LR,
    RANDOM_SEED,
)
from dataset import load_data
from model import TopicMLP


PROJECT_DIR = Path(__file__).resolve().parent


def run_script(script_name: str):
    script_path = PROJECT_DIR / script_name
    if not script_path.exists():
        print(f"Скрипт не найден: {script_path}")
        sys.exit(1)

    print(f"Запуск скрипта: {script_name}")
    result = subprocess.run([sys.executable, script_path.as_posix()], check=False)

    if result.returncode != 0:
        print(f"Скрипт {script_name} завершился с ошибкой. Код: {result.returncode}")
        sys.exit(result.returncode)


def ensure_data_ready():
    data_dir = DATA_PATH.parent
    raw_csv = data_dir / "lenta-ru-news.csv"
    prepared_csv = DATA_PATH

    data_dir.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not raw_csv.exists():
        print(f"Исходный датасет не найден: {raw_csv}")
        print("Будет выполнена загрузка датасета.")
        run_script("download_data.py")

    if not raw_csv.exists():
        print(f"Ошибка: файл {raw_csv} не появился после скачивания.")
        sys.exit(1)

    if not prepared_csv.exists():
        print(f"Подготовленный датасет не найден: {prepared_csv}")
        print("Будет выполнена подготовка датасета.")
        run_script("prepare_lenta.py")

    if not prepared_csv.exists():
        print(f"Ошибка: файл {prepared_csv} не появился после подготовки.")
        sys.exit(1)

    print("Данные готовы.")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def accuracy_from_logits(logits, y):
    preds = logits.argmax(dim=1)
    return (preds == y).float().mean().item()


def plot_label_distribution(df: pd.DataFrame, out_path: Path):
    if "label" in df.columns:
        col = "label"
    elif "topic" in df.columns:
        col = "topic"
    else:
        print(
            "Не найден столбец 'label' или 'topic' в датасете, "
            "график распределения классов не будет построен."
        )
        return

    counts = df[col].value_counts().sort_index()

    plt.figure(figsize=(6, 4))
    counts.plot(kind="bar")
    plt.title("Распределение классов")
    plt.xlabel("Тема")
    plt.ylabel("Количество текстов")
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"График распределения классов сохранен в {out_path}")


def plot_training_curves(history: dict, out_path: Path):
    epochs = history["epoch"]
    train_loss = history["train_loss"]
    train_acc = history["train_acc"]
    val_acc = history["val_acc"]

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, marker="o")
    plt.title("Функция потерь (train_loss)")
    plt.xlabel("epoch")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc, marker="o", label="train_acc")
    plt.plot(epochs, val_acc, marker="o", label="val_acc")
    plt.title("Точность (train_acc, val_acc)")
    plt.xlabel("epoch")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"График обучения сохранен в {out_path}")


def evaluate_full(model, loader, device):
    model.eval()
    all_true = []
    all_pred = []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            y = y.to(device)
            logits = model(X)
            preds = logits.argmax(dim=1)
            all_true.append(y.cpu().numpy())
            all_pred.append(preds.cpu().numpy())

    return np.concatenate(all_true), np.concatenate(all_pred)


def plot_confusion(y_true, y_pred, labels, out_path: Path):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", colorbar=True)
    plt.title("Матрица ошибок")
    plt.xticks(rotation=45)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Матрица ошибок сохранена в {out_path}")


def main():
    set_seed(RANDOM_SEED)
    ensure_data_ready()

    try:
        df = pd.read_csv(DATA_PATH)
        plot_label_distribution(df, MODEL_DIR / "class_distribution.png")
    except FileNotFoundError:
        print(f"Файл данных {DATA_PATH} не найден, пропускаю график распределения.")

    train_ds, val_ds, test_ds, vectorizer, labels = load_data()

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

    input_dim = train_ds.X.shape[1]
    num_classes = len(labels)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TopicMLP(input_dim, num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        batches = 0

        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_acc += accuracy_from_logits(logits, y)
            batches += 1

        train_loss = total_loss / batches
        train_acc = total_acc / batches

        model.eval()
        val_acc_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)
                y = y.to(device)
                logits = model(X)
                val_acc_sum += accuracy_from_logits(logits, y)
                val_batches += 1
        val_acc = val_acc_sum / max(val_batches, 1)

        print(
            f"Epoch {epoch}/{EPOCHS}  "
            f"| train_loss={train_loss:.4f}  "
            f"| train_acc={train_acc:.3f}  "
            f"| val_acc={val_acc:.3f}"
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": input_dim,
                    "num_classes": num_classes,
                    "labels": labels,
                },
                MODEL_PATH,
            )
            joblib.dump(vectorizer, VECTORIZER_PATH)
            print(f"Лучшая модель сохранена в {MODEL_PATH}")
            print(f"TF-IDF сохранен в {VECTORIZER_PATH}")

    plot_training_curves(history, MODEL_DIR / "train_curves.png")

    if MODEL_PATH.exists():
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        labels_for_plot = checkpoint.get("labels", labels)
    else:
        labels_for_plot = labels
        print("Файл лучшей модели не найден, оценка будет выполнена по текущей модели.")

    y_true, y_pred = evaluate_full(model, test_loader, device)
    plot_confusion(y_true, y_pred, labels_for_plot, MODEL_DIR / "confusion_matrix.png")


if __name__ == "__main__":
    main()
