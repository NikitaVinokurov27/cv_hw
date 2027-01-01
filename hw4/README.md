# HW 4 — поиск по породе

По фотографии ищу пять похожих снимков в Oxford-IIIT Pet. Результат засчитывается, если порода совпадает. [Условие задания](https://github.com/MMotionMan/cv_lectures/blob/main/04/HW_03.md)

**Итог на тесте:** у замороженной ResNet18 mAP **0,8875**, у лучшей обученной модели **0,8656**. В [отчёте](results/report.md) есть таблицы, графики и разбор ошибок.

## Что сравнивал

| Вариант | Что обучалось |
| --- | --- |
| A | Бейзлайн без обучения, признаки ResNet18 размерности 512 |
| B | Проекция в 128 измерений, случайный выбор триплетов |
| C | Та же проекция, batch-hard |
| D | Batch-hard, проекция и последний блок ResNet18 |

У B–D одинаковые начальные веса проекции, батчи и аугментации. Три эпохи по 48 шагов на CPU. В каждом батче восемь пород по четыре снимка. Модель для теста выбрана по mAP на валидации.

## Как запустить

Из корня репозитория в Bash с Python 3.11.

```bash
cd hw4
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

В `DATA` нужен путь к папке с `images/` и `annotations/`. Если датасет уже скачан, достаточно задать этот путь. Для контрольного прогона использовал следующую ревизию зеркала.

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
