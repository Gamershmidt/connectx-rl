"""Статичные картинки для README из сохранённых результатов ДЗ3 (results/hw3).

opponents.png      — score против каждого соперника: baseline, лучшая модель, эталонные игроки.
missed_blocks.png  — тепловая карта доски: доля незакрытых угроз в зависимости от клетки угрозы.

    python -m connectx_rl.readme_figures
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import plotting
from .board import COLS, H, ROWS
from .hw3 import read_games
from .hw3_report import analyze_records
from .model import DQNAgent

OPP = {"random": "случайный", "tactical": "тактик", "lookahead": "поиск\nна 3 хода", "kaggle_negamax": "агент\nKaggle",
       "lookahead1": "поиск\nна 1 ход", "lookahead2": "поиск\nна 2 хода", "lookahead4": "поиск\nна 4 хода"}
NAMES = {"baseline_dqn": "baseline ДЗ1", "threats_shaped_mlp": "лучшая модель"}


def opponents_figure(summary: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    d = summary["diag"]
    no = summary["R4"]["new_opponents"]
    order = ["random", "lookahead1", "tactical", "kaggle_negamax", "lookahead2", "lookahead", "lookahead4"]

    def score(stats_diag, stats_new, o):
        return stats_diag["per_opponent"][o] if o in stats_diag["per_opponent"] else stats_new["per_opponent"][o]

    series = [("baseline ДЗ1", d["reference"], no["stats"]["baseline_dqn"], plotting.SERIES[0]),
              ("лучшая модель", d["selected"], no["stats"]["threats_shaped_mlp"], plotting.SERIES[1])]
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    xs = np.arange(len(order))
    for i, (name, sd, sn, color) in enumerate(series):
        v = [score(sd, sn, o) for o in order]
        ax.bar(xs + (i - 0.5) * 0.38, v, width=0.36, color=color, label=name)
        for x, y in zip(xs + (i - 0.5) * 0.38, v):
            ax.text(x, y + 0.015, f"{y:.2f}".replace(".", ","), ha="center", fontsize=7, color=plotting.TEXT2, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.1", fc=plotting.SURFACE, ec="none"))
    tac = [score(d["references"]["tactical"], no["references"]["tactical"], o) for o in order]
    ax.scatter(xs, tac, marker="_", s=500, color=plotting.TEXT, zorder=3, label="эталон: тактик")
    ax.axvspan(3.5, len(order) - 0.5, color=plotting.GRID, alpha=0.5, lw=0)
    ax.text(len(order) - 0.55, 0.93, "соперники с перебором\nна 2 хода и глубже", ha="right", fontsize=8, color=plotting.TEXT2)
    ax.set_xticks(xs, [OPP[o] for o in order], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score (1 — всегда побеждает)")
    ax.set_title("Против кого модель сильна, а против кого нет")
    ax.legend(fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.62))
    plotting.save(fig, out)


def missed_blocks_figure(games: Path, out: Path, seeds=range(5)) -> None:
    import matplotlib.pyplot as plt

    rows = [r for r in read_games(games) if r["condition"] == "seed=5000"]
    mats = {}
    for arm in ("baseline_dqn", "threats_shaped_mlp"):
        num, den = np.zeros((ROWS, COLS)), np.zeros((ROWS, COLS))
        for s in seeds:
            recs = [r for r in rows if r["arm"] == arm and r["seed"] == s]
            decs, _ = analyze_records(recs, DQNAgent.from_checkpoint(f"runs/{arm}/seed{s}/best.pt"), dict(arm=arm, seed=s))
            for d in decs:
                if d["situation"] != "block":
                    continue
                c = d["crit_col"]
                r = ROWS - 1 - (d["_board"].heights[c] - c * H)  # строка сверху, как на доске
                den[r, c] += 1
                num[r, c] += d["error"] is not None
        mats[arm] = (num, den)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5))
    for ax, (arm, (num, den)) in zip(axes, mats.items()):
        rate = np.where(den >= 20, num / np.maximum(den, 1), np.nan)
        im = ax.imshow(rate, cmap="Reds", vmin=0, vmax=1)
        ax.grid(False)
        for r in range(ROWS):
            for c in range(COLS):
                if not np.isnan(rate[r, c]):
                    ax.text(c, r, f"{100 * rate[r, c]:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if rate[r, c] > 0.6 else plotting.TEXT)
        total = num.sum() / den.sum()
        ax.set_title(f"{NAMES[arm]}: в среднем {100 * total:.0f}%", fontsize=10)
        ax.set_xticks(range(COLS), [str(c) for c in range(COLS)])
        ax.set_yticks([])
        ax.set_xlabel("столбец")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02, label="доля незакрытых угроз, %")
    fig.suptitle("Где на доске модели не закрывают угрозу соперника (клетка угрозы; пусто — меньше 20 случаев)",
                 fontsize=10, fontweight="bold", y=1.02)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results/hw3")
    p.add_argument("--out-dir", default="results/figures")
    args = p.parse_args()
    plotting.setup()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res = Path(args.results)
    opponents_figure(json.loads((res / "summary.json").read_text()), out / "opponents.png")
    missed_blocks_figure(res / "games" / "diag.csv.gz", out / "missed_blocks.png")
    print(f"готово: {out / 'opponents.png'}, {out / 'missed_blocks.png'}")


if __name__ == "__main__":
    main()
