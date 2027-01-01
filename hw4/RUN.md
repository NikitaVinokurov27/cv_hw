# Воспроизведение эксперимента

Для запуска требуется Python 3.11 и Bash. Команды выполняются из корня репозитория.

## Окружение

```bash
cd hw4
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Данные

```bash
DATA="$PWD/runs/oxford-iiit-pet"
git init "$DATA"
git -C "$DATA" fetch --depth 1 https://github.com/ml4py/dataset-iiit-pet.git ebb5f9e482d0597e7eb4a92f24c7275e83b96140
git -C "$DATA" checkout --detach FETCH_HEAD
```

Если датасет уже доступен локально, `DATA` указывает на каталог с папками `images/` и `annotations/`; этот этап не требуется.

## Обучение, оценка и визуальный поиск

```bash
WEIGHTS="$PWD/runs/resnet18-f37072fd.pth"
RUN="$PWD/runs/reference"
mkdir -p runs
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o "$WEIGHTS"

python train.py --data "$DATA" --weights "$WEIGHTS" --output "$RUN"
python evaluate.py --data "$DATA" --weights "$WEIGHTS" --run "$RUN"
python verify_index.py "$RUN"
python figures.py --data "$DATA" --run "$RUN" --output "$RUN/figures"
python search.py "$DATA/images/boxer_161.jpg" --run "$RUN" --weights "$WEIGHTS"
```

Чекпойнты и индексы сохраняются в `runs/reference`. Параметр `--model A` в команде поиска используется для сравнения с базовой моделью.

[Результаты эксперимента](results/report.md) · [Описание работы](README.md)
