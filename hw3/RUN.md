# Запуск ДЗ 3

Python 3.11. Команды из корня репозитория.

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
