import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
SRC_PATH = BASE_DIR / "data" / "lenta-ru-news.csv"
DST_PATH = BASE_DIR / "data" / "news.csv"


TOPIC_MAP = {
    "Спорт": "спорт",

    "Экономика": "экономика",
    "Бизнес": "экономика",
    "Финансы": "экономика",

    "Политика": "политика",
    "Россия": "политика",
    "Мир": "политика",
    "Бывший СССР": "политика",
    "Безопасность": "политика",

    "Наука и техника": "технологии",
    "Наука": "технологии",
    "Технологии": "технологии",
    "Интернет и СМИ": "технологии",

    "Культура": "общество",
    "Путешествия": "общество",
    "Из жизни": "общество",
    "Ценности": "общество",
    "Реклама": "общество",
    "Мотор": "общество",
    "Дом": "общество",
    "Лента добра": "общество",
    "Библиотека": "общество",

}

def main():
    if not SRC_PATH.exists():
        raise FileNotFoundError(
            f"Не найден {SRC_PATH}. "
            f"Скачай 'lenta-ru-news.csv' из репозитория Lenta.Ru-News-Dataset "
            f"и положи его в папку data/."
        )

    df = pd.read_csv(SRC_PATH)

    required_cols = {"title", "text", "topic"}
    if not required_cols.issubset(df.columns):
        raise ValueError(
            f"Ожидались колонки {required_cols}, а есть {set(df.columns)}."
        )

    df = df[["title", "text", "topic"]].copy()

    df["text_full"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).str.strip()

    def map_topic(t):
        t = str(t)
        if t in TOPIC_MAP:
            return TOPIC_MAP[t]
        return "общество"

    df["label"] = df["topic"].apply(map_topic)

    df = df[df["text_full"].str.len() > 30].copy()

    out = df[["text_full", "label"]].rename(columns={"text_full": "text"})

    out = out.sample(frac=1.0, random_state=42).reset_index(drop=True)

    max_rows = 50000
    if len(out) > max_rows:
        out = out.iloc[:max_rows].copy()

    DST_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(DST_PATH, index=False)

    print(f"Готово. Сохранен датасет {DST_PATH} с {len(out)} строк.")
    print("Примеры меток:", out['label'].value_counts())


if __name__ == "__main__":
    main()
