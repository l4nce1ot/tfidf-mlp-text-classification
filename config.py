from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "news.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "topic_mlp.pth"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"

RANDOM_SEED = 42
MAX_FEATURES = 20000      # размер словаря TF-IDF
BATCH_SIZE = 64
EPOCHS = 10
LR = 1e-3
