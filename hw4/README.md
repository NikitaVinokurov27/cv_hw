# HW 4 — поиск по породе

По запросу возвращаются пять похожих фото из Oxford-IIIT Pet. Попадание — фото той же породы. [Условие задания](https://github.com/MMotionMan/cv_lectures/blob/main/04/HW_03.md)

На тесте замороженная ResNet18 получила mAP **0,8875**, лучший обученный вариант — **0,8656**. [Результаты и примеры поиска](results/report.md)

## Что сравнивал

| Вариант | Что обучалось |
| --- | --- |
| A | Бейзлайн без обучения, признаки ResNet18 размерности 512 |
| B | Проекция в 128 измерений, случайный выбор триплетов |
| C | Та же проекция, batch-hard |
| D | Batch-hard, проекция и последний блок ResNet18 |

У B–D одинаковые начальные веса проекции, батчи и аугментации. Три эпохи по 48 шагов, в батче восемь пород по четыре снимка.

## Как запустить

Из корня репозитория в Bash с Python 3.11.

```bash
cd hw4
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Если датасет уже скачан, пропусти этот блок и задай `DATA` с путём к папке с `images/` и `annotations/`.

```bash
DATA="$PWD/runs/oxford-iiit-pet"
git init "$DATA"
git -C "$DATA" fetch --depth 1 https://github.com/ml4py/dataset-iiit-pet.git ebb5f9e482d0597e7eb4a92f24c7275e83b96140
git -C "$DATA" checkout --detach FETCH_HEAD
```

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

Чекпойнты и индексы появятся в `runs/reference`. Чтобы посмотреть выдачу бейзлайна, добавь к последней команде `--model A`.
