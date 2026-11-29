#!/usr/bin/env bash
# ДЗ3: configs -> train -> evaluate -> report. Готовые обучения и партии не пересчитываются.
#   SMOKE=1 bash scripts/run_hw3.sh                 # уменьшенный прогон всех стадий, ~5 минут
#   bash scripts/run_hw3.sh                         # полный прогон (25 обучений ~15 мин + ~250 оценок ~1 ч на 15 ядрах)
#   bash scripts/run_hw3.sh --stage report          # только пересобрать отчёт и графики из сохранённых партий
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
PY=${PYTHON:-.venv/bin/python}
exec "$PY" -m connectx_rl.hw3 "$@"
