Перед запуском необходимо установить зависимости:

Python 3.10
Установка библиотек: pip install -r requirements.txt


Тематическая классификация новостных текстов с помощью нейронной сети

Модель классификации текстов по 5 темам:
- общество
- политика
- спорт
- технологии
- экономика


Структура:
config.py - конфигурация проекта
download_data.py - скачивание датасета Lenta.ru
prepare_lenta.py - очистка исходного датасета Lenta.ru, результат помещается в data/news.csv
dataset.py - загрузка и подготовка данных
model.py - архитектура
train.py - обучение модели
infer.py - загрузка и предсказание тематики


Lenta.Ru News Dataset
https://github.com/yutkin/Lenta.Ru-News-Dataset

Набор новостей Lenta.Ru:
data/news.csv – подготовленный датасет


Запуск обучения
python train.py

Классификация текста 
python infer.py

