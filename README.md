# ConnectX: агент для «Четыре в ряд» на обучении с подкреплением

Double DQN агент для [Kaggle ConnectX](https://www.kaggle.com/competitions/connectx) (поле 6×7, четыре в ряд). Проект курса ML R&D, сделан в три этапа: baseline, улучшения, анализ ошибок.

<p align="center"><img src="results/figures/demo_game.gif" alt="Партия лучшей модели против тактика" width="420"></p>
<p align="center"><sub>Реальная партия: лучшая модель (X) против тактика. Под доской — Q-значения сети на ходах агента.</sub></p>

## Результаты

| Этап | Что сделано | macro score | Отчёт |
|---|---|---:|---|
| **ДЗ1** | Постановка задачи, протокол оценки, Double DQN против случайного соперника | 0,293 | [homework1.md](homework1.md) |
| **ДЗ2** | 4 улучшения, 7 абляций и контрастов. Сработало одно: признаки угроз на входе + штраф за тактическую ошибку | **0,345** (baseline 0,285) | [homework2.md](homework2.md) |
| **ДЗ3** | Ошибки, срезы и 4 проверки устойчивости лучшей модели | 0,342 (baseline 0,287) | [homework3.md](homework3.md) |

**macro score** — среднее очков против четырёх соперников (случайный, тактик, поиск на 3 хода, агент Kaggle); победа 1, ничья 0,5, поражение 0. Для масштаба: случайный игрок ≈ 0,14, тактик ≈ 0,47, поиск на 3 хода ≈ 0,85. Каждая модель обучена пятью запусками.

### Что умеет лучшая модель

<p align="center"><img src="results/figures/compare_game.gif" alt="Одна и та же партия: baseline и лучшая модель" width="640"></p>
<p align="center"><sub>Одна и та же партия против тактика: то же начало, те же ходы соперника. Baseline не закрывает угрозу (×) и проигрывает, лучшая модель закрывает её и выигрывает.</sub></p>

| | baseline | лучшая модель |
|---|---:|---:|
| берёт победу в один ход | 71% | **90%** |
| закрывает угрозу соперника | 14% | **51%** |
| не подставляется под угрозу | 77% | 74% |

| Сильные стороны | Слабые стороны |
|---|---|
| Прирост над baseline держится при смене seed обучения, набора партий и начала партии | Почти не обыгрывает соперников с перебором на 2 хода и глубже |
| Против поиска на 1 ход играет лучше простого тактика | На заполненной доске пропускает около 69% угроз |
| Агент — один файл без перебора, ход за один проход сети | Не видит вилок; защита держится на точном расчёте признаков угроз |

![Score против каждого соперника](results/figures/opponents.png)

![Где модели не закрывают угрозу](results/figures/missed_blocks.png)

Лучшая модель почти всегда закрывает угрозы в нижнем ряду (14–43% пропусков), но выше по доске и у краёв всё ещё пропускает большинство. Подробный разбор: [homework3.md](homework3.md).

Все оценки локальные, рейтинг на Kaggle не измерялся.

## Быстрый старт

Нужен Python 3.11, видеокарта не нужна.

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt
export PYTHONPATH=src
.venv/bin/python -m pytest -q tests          # тесты, около 10 секунд
SMOKE=1 bash scripts/run_hw3.sh              # уменьшенный прогон ДЗ3, около 5 минут
.venv/bin/python -m connectx_rl.animate --mode compare && .venv/bin/python -m connectx_rl.readme_figures   # картинки README
```

| Этап | Полный прогон | Только отчёт из сохранённых партий |
|---|---|---|
| ДЗ1 | `bash scripts/run_baseline.sh --experiment baseline_repro` (~20 мин) | `python -m connectx_rl.report --config configs/baseline.yaml` |
| ДЗ2 | `bash scripts/run_hw2.sh` (несколько часов на 15 ядрах) | `bash scripts/run_hw2.sh --stage report` |
| ДЗ3 | `bash scripts/run_hw3.sh` (~1 ч 15 мин на 15 ядрах) | `bash scripts/run_hw3.sh --stage report` |

Готовые обучения и партии скрипты не пересчитывают. Раунд 2 ДЗ2 запускается с ключом `--registry configs/hw2_round2/experiments.yaml`.

**Агенты для Kaggle** (один файл, проверены в официальной среде):
- [submission/main_threats_shaped.py](submission/main_threats_shaped.py) — лучшая модель, запуск с лучшей валидацией;
- [submission/main.py](submission/main.py) — baseline ДЗ1.

## Структура

```text
homework1.md, homework2.md, homework3.md   # отчёты по этапам
configs/                                   # baseline.yaml; реестры и конфиги ДЗ2 (hw2/, hw2_round2/) и ДЗ3 (hw3/)
scripts/                                   # run_baseline.sh, run_hw2.sh, run_hw3.sh
src/connectx_rl/
    board.py, agents.py                    # правила игры, признаки угроз, соперники
    model.py, train.py                     # сеть и обучение (Double DQN)
    evaluate.py, report.py                 # партии, метрики, бутстреп-ДИ
    hw2.py, hw3.py, hw3_report.py          # конвейеры ДЗ2 и ДЗ3
    export_submission.py                   # агент для Kaggle одним файлом
    animate.py, readme_figures.py          # GIF и графики для README
tests/                                     # 316 тестов
runs/<эксперимент>/seed*/                  # веса, история и конфиг каждого обучения
results/                                   # партии, отчёты, графики, CSV по этапам (baseline_dqn/, hw2*/, hw3/)
submission/                                # агенты для Kaggle и их проверки
```
