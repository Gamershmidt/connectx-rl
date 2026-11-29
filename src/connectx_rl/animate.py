"""GIF с реальными партиями для README.

demo    — партия лучшей модели: первая по номеру выигранная партия заданного запуска против заданного
          соперника, где агент хотя бы раз закрыл угрозу; подписи ходов и Q-значения сети.
compare — baseline и лучшая модель играют одну и ту же партию (то же начало и та же случайность
          соперника): первая по номеру партия, где лучшая модель выиграла, а baseline проиграл из-за
          незакрытой угрозы.

Партии берутся из сохранённых партий ДЗ3 (results/hw3/games/diag.csv.gz).

    python -m connectx_rl.animate                      # results/figures/demo_game.gif
    python -m connectx_rl.animate --mode compare       # results/figures/compare_game.gif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import plotting
from .board import COLS, H, ROWS, Board, completing_cells
from .hw3 import read_games
from .hw3_report import classify
from .model import DQNAgent

ACT = {"win": "взял победу", "block": "закрыл угрозу", "safe": "", "unsafe": "ход под угрозу"}
OPP = {"tactical": "тактик", "random": "случайный", "lookahead": "поиск на 3 хода", "kaggle_negamax": "агент Kaggle"}


def pick_game(games: Path, arm: str, seed: int, opponent: str, agent: DQNAgent) -> dict:
    rows = [r for r in read_games(games) if r["arm"] == arm and r["seed"] == seed and r["opponent"] == opponent
            and r["result"] == 1.0 and 15 <= r["length"] <= 25]
    for r in sorted(rows, key=lambda r: r["game_id"]):
        b, me = Board(), 0 if r["agent_first"] else 1
        blocks = 0
        for i, m in enumerate(r["moves"]):
            if i >= r["opening"] and b.to_move == me:
                blocks += classify(b, m, agent)["action"] == "block"
            b.play(m)
        if blocks:
            return r
    raise ValueError("подходящая партия не найдена")


def render(rec: dict, agent: DQNAgent, out: Path, opponent: str) -> None:
    plotting.setup()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle, Rectangle

    me = 0 if rec["agent_first"] else 1
    colors = {0: "#e34948", 1: "#eda100"}
    frames, b = [], Board()
    frames.append(dict(board=b.copy(), last=None, text="Начало партии", q=None))
    for i, m in enumerate(rec["moves"]):
        who = b.to_move
        if i < rec["opening"]:
            text, q = f"ход {i + 1}: случайное начало", None
        elif who == me:
            d = classify(b, m, agent)
            text = f"ход {i + 1}: агент" + (f" — {ACT[d['action']]}" if ACT[d["action"]] else "")
            q = (d["q"], d["legal"], m)
        else:
            text, q = f"ход {i + 1}: соперник ({OPP.get(opponent, opponent)})", None
        b.play(m)
        frames.append(dict(board=b.copy(), last=(m, b.heights[m] - 1 - m * H), text=text, q=q))
    frames[-1]["text"] += " · агент выиграл" if rec["result"] == 1.0 else ""
    frames += [frames[-1]] * 3  # пауза в конце

    fig, ax = plt.subplots(figsize=(5.3, 4.6))
    sym = "X" if me == 0 else "O"
    agent_color = "красные" if me == 0 else "жёлтые"

    def draw(k: int) -> None:
        ax.clear()
        f = frames[k]
        bb: Board = f["board"]
        grid = bb.to_grid()
        ax.add_patch(Rectangle((-0.5, -0.5), COLS, ROWS, color="#2a5aa6"))
        opp_cells = completing_cells(bb.bb[1 - bb.to_move], bb.mask) if bb.winner() is None else 0
        for r in range(ROWS):
            for c in range(COLS):
                y, v = ROWS - 1 - r, int(grid[r, c])
                ax.add_patch(Circle((c, y), 0.4, color="#fcfcfb" if v == 0 else colors[v - 1]))
        if f["last"]:
            c, y = f["last"]
            ax.add_patch(Circle((c, y), 0.44, fill=False, lw=2.5, ec="black"))
        if f["q"]:
            q, legal, m = f["q"]
            for c in range(COLS):
                ax.text(c, -0.85, "—" if c not in legal else f"{q[c]:+.2f}".replace(".", ","), ha="center", fontsize=7,
                        fontweight="bold" if c == m else "normal", color="black" if c == m else plotting.TEXT2)
            ax.text(-0.5, -1.35, "Q-значения сети по столбцам (жирным — выбранный ход)", fontsize=7, color=plotting.TEXT2)
        ax.set_title(f["text"], fontsize=10)
        ax.set_xlim(-0.6, COLS - 0.4)
        ax.set_ylim(-1.55, ROWS - 0.4)
        ax.set_aspect("equal")
        ax.axis("off")

    fig.suptitle(f"Лучшая модель ({sym}, {agent_color}) против соперника «{OPP.get(opponent, opponent)}»", fontsize=9.5, fontweight="bold")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.02)
    anim = FuncAnimation(fig, draw, frames=len(frames))
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=1.2), dpi=80)
    plt.close(fig)


def pick_pair(games: Path, sel: str, ref: str, seed: int, opponent: str) -> tuple[dict, dict]:
    from .hw3_report import analyze_records

    rows = [r for r in read_games(games) if r["seed"] == seed and r["opponent"] == opponent]
    a = {r["game_id"]: r for r in rows if r["arm"] == sel}
    b = {r["game_id"]: r for r in rows if r["arm"] == ref}
    ref_agent = DQNAgent.from_checkpoint(f"runs/{ref}/seed{seed}/best.pt")
    for g in sorted(a):
        if a[g]["result"] == 1.0 and b[g]["result"] == 0.0 and max(a[g]["length"], b[g]["length"]) <= 21:
            _, info = analyze_records([b[g]], ref_agent, dict(arm=ref, seed=seed))
            if info[0]["cause"] == "missed_block":
                return a[g], b[g]
    raise ValueError("подходящая пара партий не найдена")


def game_frames(rec: dict, agent: DQNAgent) -> list[dict]:
    """Кадр на каждый полуход: доска, последний ход, подпись, ошибка агента."""
    me = 0 if rec["agent_first"] else 1
    b, out = Board(), [dict(board=Board(), last=None, text="начало", bad=False)]
    for i, m in enumerate(rec["moves"]):
        text, bad = ("случайное начало" if i < rec["opening"] else "ход соперника"), False
        if i >= rec["opening"] and b.to_move == me:
            d = classify(b, m, agent)
            text = {"win": "взял победу", "block": "закрыл угрозу"}.get(d["action"], "ход агента")
            if d["error"] == "missed_block":
                text, bad = "не закрыл угрозу!", True
        b.play(m)
        out.append(dict(board=b.copy(), last=(m, b.heights[m] - 1 - m * H), text=text, bad=bad))
    out[-1]["text"] = "агент выиграл" if rec["result"] == 1.0 else "агент проиграл"
    out[-1]["end"] = True
    return out


def render_compare(sel_rec: dict, ref_rec: dict, sel_agent: DQNAgent, ref_agent: DQNAgent, out: Path, opponent: str) -> None:
    plotting.setup()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle, Rectangle

    sides = [("baseline ДЗ1", game_frames(ref_rec, ref_agent)), ("лучшая модель", game_frames(sel_rec, sel_agent))]
    n = max(len(f) for _, f in sides) + 3
    colors = {1: "#e34948", 2: "#eda100"}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.1))
    sym = "X" if sel_rec["agent_first"] else "O"

    def draw(k: int) -> None:
        for ax, (name, frames) in zip(axes, sides):
            ax.clear()
            f = frames[min(k, len(frames) - 1)]
            bb: Board = f["board"]
            grid = bb.to_grid()
            ax.add_patch(Rectangle((-0.5, -0.5), COLS, ROWS, color="#2a5aa6"))
            playable = set()
            if bb.winner() is None and not f.get("end"):
                playable = {c for c in bb.winning_moves(1 - bb.to_move)} if bb.to_move == (0 if sel_rec["agent_first"] else 1) else set()
            for r in range(ROWS):
                for c in range(COLS):
                    y, v = ROWS - 1 - r, int(grid[r, c])
                    ax.add_patch(Circle((c, y), 0.4, color="#fcfcfb" if v == 0 else colors[v]))
            for c in playable:  # угроза соперника, которую агент должен закрыть сейчас
                ax.text(c, bb.heights[c] - c * H, "×", ha="center", va="center", fontsize=16, color="#b3261e", fontweight="bold")
            if f["last"]:
                ax.add_patch(Circle(f["last"], 0.44, fill=False, lw=2.5, ec="#b3261e" if f["bad"] else "black"))
            color = "#b3261e" if f["bad"] or f["text"] == "агент проиграл" else ("#1b7f3a" if f["text"] in ("агент выиграл", "закрыл угрозу", "взял победу") else plotting.TEXT)
            ax.set_title(f"{name}\n{f['text']}", fontsize=10, color=color, fontweight="bold")
            ax.set_xlim(-0.6, COLS - 0.4)
            ax.set_ylim(-0.6, ROWS - 0.4)
            ax.set_aspect("equal")
            ax.axis("off")

    fig.suptitle(f"Одна и та же партия против соперника «{OPP.get(opponent, opponent)}» (агент — {sym}; × — угроза соперника)",
                 fontsize=9.5, fontweight="bold")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.01, wspace=0.05)
    anim = FuncAnimation(fig, draw, frames=n)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=1.2), dpi=80)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--games", default="results/hw3/games/diag.csv.gz")
    p.add_argument("--arm", default="threats_shaped_mlp")
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--opponent", default="tactical")
    p.add_argument("--mode", default="demo", choices=["demo", "compare"])
    p.add_argument("--reference", default="baseline_dqn")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if args.mode == "compare":
        out = Path(args.out or "results/figures/compare_game.gif")
        sel_rec, ref_rec = pick_pair(Path(args.games), args.arm, args.reference, args.seed, args.opponent)
        render_compare(sel_rec, ref_rec, DQNAgent.from_checkpoint(f"runs/{args.arm}/seed{args.seed}/best.pt"),
                       DQNAgent.from_checkpoint(f"runs/{args.reference}/seed{args.seed}/best.pt"), out, args.opponent)
        print(f"{out}: партия {sel_rec['game_id']}, baseline {ref_rec['length']} ходов, модель {sel_rec['length']} ходов")
        return
    args.out = args.out or "results/figures/demo_game.gif"
    agent = DQNAgent.from_checkpoint(f"runs/{args.arm}/seed{args.seed}/best.pt")
    rec = pick_game(Path(args.games), args.arm, args.seed, args.opponent, agent)
    render(rec, agent, Path(args.out), args.opponent)
    print(f"{args.out}: партия {rec['game_id']}, {rec['length']} ходов")


if __name__ == "__main__":
    main()
