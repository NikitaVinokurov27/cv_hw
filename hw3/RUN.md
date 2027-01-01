# Воспроизведение эксперимента

Для запуска требуется Python 3.11 и Bash. Команды выполняются из корня репозитория.

## Подготовка окружения и данных

```bash
cd hw3
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

DATA="runs/VOC2012"
python download_voc.py "$DATA"
```

При наличии локальной копии Pascal VOC 2012 переменная `DATA` может ссылаться на её каталог; повторное скачивание не требуется.

## Обучение и оценка

```bash
python train.py --data "$DATA" --output runs/hw3
python evaluate.py --data "$DATA" --run runs/hw3 --output runs/hw3
```

## Проверка сохранённых результатов

В `results/` находятся веса трёх моделей и результаты эксперимента. Для их проверки без повторного обучения:

```bash
python evaluate.py --data "$DATA" --run results --output runs/check
```

[Результаты эксперимента](results/report.md) · [Описание работы](README.md)
