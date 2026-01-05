from __future__ import annotations

import bz2
import shutil
import sys
import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError


DATA_DIR = Path("data")
DATASET_URL = "https://github.com/yutkin/Lenta.Ru-News-Dataset/releases/download/v1.1/lenta-ru-news.csv.bz2"
ARCHIVE_NAME = "lenta-ru-news.csv.bz2"
CSV_NAME = "lenta-ru-news.csv"


def print_progress(downloaded: int, total: int) -> None:
    if total <= 0:
        sys.stdout.write(f"\rСкачано: {downloaded / (1024 * 1024):.1f} МБ")
        sys.stdout.flush()
        return

    percent = downloaded * 100 / total
    sys.stdout.write(
        f"\rСкачано: {downloaded / (1024 * 1024):.1f} МБ из {total / (1024 * 1024):.1f} МБ ({percent:.1f}%)"
    )
    sys.stdout.flush()


def download(url: str, dst: Path) -> None:
    def reporthook(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        print_progress(downloaded, total_size)

    try:
        urllib.request.urlretrieve(url, dst.as_posix(), reporthook=reporthook)
        sys.stdout.write("\n")
    except HTTPError as e:
        raise RuntimeError(f"Не удалось скачать файл. HTTP ошибка: {e.code}. URL: {url}") from e
    except URLError as e:
        raise RuntimeError(f"Не удалось скачать файл. Ошибка сети: {e.reason}. URL: {url}") from e


def decompress_bz2(src: Path, dst: Path) -> None:
    with bz2.open(src, "rb") as f_in, open(dst, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    archive_path = DATA_DIR / ARCHIVE_NAME
    csv_path = DATA_DIR / CSV_NAME

    if csv_path.exists():
        print(f"Файл уже существует: {csv_path}")
        return

    if not archive_path.exists():
        print(f"URL: {DATASET_URL}")
        download(DATASET_URL, archive_path)
        print(f"Архив сохранен: {archive_path}")
    else:
        print(f"Архив уже существует: {archive_path}")

    print("Распаковка архива")
    decompress_bz2(archive_path, csv_path)
    print(f"Готово. CSV сохранен: {csv_path}")

if __name__ == "__main__":
    main()
