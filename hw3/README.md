# ДЗ 3. Сегментация на Pascal VOC 2012

U-Net, обученный с нуля. С BCE + Dice получилось **0,6272 mIoU** на валидации.

[Отчёт с графиками и масками](results/report.md)

## Запуск

Команды из корня репозитория. Нужен Python 3.11.

```bash
cd hw3
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

DATA="runs/VOC2012"
python download_voc.py "$DATA"
python train.py --data "$DATA" --output runs/hw3
python evaluate.py --data "$DATA" --run runs/hw3 --output runs/hw3
```

Если данные уже скачаны, впиши путь к своей папке `VOC2012` в `DATA` и пропусти скачивание. Готовые веса лежат в `results/`. Чтобы проверить их, запусти `python evaluate.py --data "$DATA" --run results --output runs/check`.
