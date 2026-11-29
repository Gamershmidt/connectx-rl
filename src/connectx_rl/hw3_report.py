"""ДЗ3, стадия report: разбор ошибок, срезы, проверки устойчивости, таблицы и графики.

Разбор ошибок строится повтором сохранённых партий: для каждого хода агента позиция
восстанавливается по записанным ходам, классифицируется (есть ли победа в 1 ход, угроза
соперника, ход-подстава) и дополняется Q-значениями той же сети. Счётчики ошибок,
пересчитанные так, обязаны совпасть со счётчиками, записанными во время партий.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import plotting
from .agents import safe_moves
from .board import COLS, H, ROWS, Board, completing_cells
from .evaluate import summarize
from .hw2 import ci_str, fmt, pct, thousands, write_csv
from .hw3 import HW2_TEST_SEED, Layout, load_hw2_test, noise_condition, read_games
from .model import DQNAgent
from .report import block_bootstrap, board_ascii, load, paired_comparison, result_arrays
from .utils import dump_json, env_info

OPP_NAMES = {"random": "случайный", "tactical": "тактик", "lookahead": "поиск на 3 хода", "kaggle_negamax": "агент Kaggle",
             "lookahead1": "поиск на 1 ход", "lookahead2": "поиск на 2 хода", "lookahead4": "поиск на 4 хода"}
SIT_NAMES = {"win": "есть победа в 1 ход", "block": "одна угроза соперника", "fork": "две угрозы соперника (вилка)",
             "trap": "есть ход-подстава", "zugzwang": "все ходы подставляют", "quiet": "спокойная позиция"}
ACT_NAMES = {"win": "взял победу", "block": "закрыл угрозу", "safe": "безопасный ход", "unsafe": "ход под победу соперника"}
ERR_OF_SIT = {"win": "missed_win", "block": "missed_block", "trap": "blunder"}
ERR_NAMES = {"missed_win": "пропуск победы в 1 ход", "missed_block": "пропуск блока", "blunder": "подстава"}
CAUSE_NAMES = {"missed_block": "не закрыта единственная угроза", "blunder": "подстава (ход под победу соперника)",
               "missed_win": "пропущена своя победа", "fork_2ply": "вилка, предотвратимая за ход до неё",
               "fork_deep": "вилка, не видимая на глубине 2 хода", "zugzwang": "цугцванг: все ходы проигрывают",
               "other": "другое"}
PHASES = [(2, 9, "2–9 фишек"), (10, 17, "10–17 фишек"), (18, 25, "18–25 фишек"), (26, 41, "26–41 фишка")]
DIR_SHIFTS = (("вертикаль", 1), ("горизонталь", H), ("диагональ", H - 1), ("диагональ", H + 1))
COL_GROUP = {0: "край (0, 6)", 6: "край (0, 6)", 1: "у края (1, 5)", 5: "у края (1, 5)", 2: "центр (2–4)", 3: "центр (2–4)", 4: "центр (2–4)"}
COL_GROUPS = ["край (0, 6)", "у края (1, 5)", "центр (2–4)"]
COUNTERS = ("win_opps", "missed_wins", "block_opps", "missed_blocks", "safe_opps", "blunders")


# ============================================================================ разбор ходов
def line_dirs(bb: int, bit: int) -> str:
    """Направления четвёрки, которую фишка `bit` достраивает для битборда `bb`."""
    b = bb | bit
    out = []
    for name, s in DIR_SHIFTS:
        m = b & (b >> s)
        if m & (m >> 2 * s) and name not in out:
            out.append(name)
    return "несколько" if len(out) > 1 else (out[0] if out else "—")


def classify(b: Board, m: int, agent: DQNAgent) -> dict:
    me = b.to_move
    legal = b.legal_moves()
    wins, threats = b.winning_moves(me), b.winning_moves(1 - me)
    if wins:
        sit, correct = "win", wins
    elif len(threats) == 1:
        sit, correct = "block", threats
    elif len(threats) >= 2:
        sit, correct = "fork", []
    else:
        safe = safe_moves(b)
        if not safe:
            sit, correct = "zugzwang", []
        elif len(safe) < len(legal):
            sit, correct = "trap", safe
        else:
            sit, correct = "quiet", legal
    bit = 1 << b.heights[m]
    if m in wins:
        act = "win"
    elif m in threats:
        act = "block"
    else:
        b.play(m)
        act = "unsafe" if b.winning_moves(1 - me) else "safe"
        b.undo(m)
    q = agent.q_values(b)
    gap = None
    if sit in ERR_OF_SIT:
        wrong = [c for c in legal if c not in correct]
        if wrong:
            gap = float(max(q[c] for c in correct) - max(q[c] for c in wrong))
    error = None
    if (sit == "win" and act != "win") or (sit == "block" and act != "block") or (sit == "trap" and act == "unsafe"):
        error = ERR_OF_SIT[sit]
    d = dict(n_pieces=b.n_moves, situation=sit, action=act, move=m, correct=correct, error=error, gap=gap,
             q=[round(float(v), 4) for v in q], legal=legal, dirs="—", crit_col=None, created_threat=None,
             blocked_instead=None, above_flagged=None, opp_threat=bool(threats))
    if sit in ("win", "block"):  # над правильной клеткой — клетка, где выиграет соперник
        opp_cells = completing_cells(b.bb[1 - me], b.mask)
        d["under_opp_threat"] = any(b.heights[c] + 1 < c * H + ROWS and opp_cells & (1 << (b.heights[c] + 1)) for c in correct)
    if sit == "win":
        d["dirs"] = line_dirs(b.bb[me], 1 << b.heights[wins[0]])
        d["crit_col"] = wins[0]
        d["blocked_instead"] = m in threats
    elif sit == "block":
        d["dirs"] = line_dirs(b.bb[1 - me], 1 << b.heights[threats[0]])
        d["crit_col"] = threats[0]
    if sit in ("block", "trap") and act in ("safe", "unsafe"):
        before = completing_cells(b.bb[me], b.mask).bit_count()
        after = completing_cells(b.bb[me] | bit, b.mask | bit).bit_count()
        d["created_threat"] = after > before
    if sit == "trap" and act == "unsafe":
        above = bit << 1
        d["above_flagged"] = bool(completing_cells(b.bb[1 - me], b.mask) & above)  # отмечено в канале 3 входа
        d["dirs"] = line_dirs(b.bb[1 - me], above)
        d["crit_col"] = m
    return d


def fork_reply(b: Board, opp: int) -> bool:
    """Есть ли у соперника (ходит сейчас) ход, после которого у него две угрозы, а у агента нет победы."""
    me = 1 - opp
    for r in b.legal_moves():
        if b.is_winning_move(r):
            return True
        b.play(r)
        ok = len(b.winning_moves(opp)) >= 2 and not b.winning_moves(me)
        b.undo(r)
        if ok:
            return True
    return False


def fork_preventing_moves(b: Board, m: int) -> list[int]:
    """Позиция за ход до вилки: ходы, после которых соперник не может ни выиграть сразу, ни поставить вилку.

    Пустой список, если выбранный ход `m` сам не допускал вилку на глубине 2 полухода или других ходов нет.
    """
    me = b.to_move

    def allows(a: int) -> bool:
        b.play(a)
        res = bool(b.winning_moves(1 - me)) or fork_reply(b, 1 - me)
        b.undo(a)
        return res

    if not allows(m):
        return []
    return [a for a in b.legal_moves() if a != m and not allows(a)]


def analyze_records(records: list[dict], agent: DQNAgent, meta: dict) -> tuple[list[dict], list[dict]]:
    """Все ходы агента с классификацией и причины поражений. Сверяет счётчики с записанными в партиях."""
    decisions, games = [], []
    for r in records:
        me = 0 if r["agent_first"] else 1
        b = Board()
        decs, boards = [], []
        for i, m in enumerate(r["moves"]):
            if i >= r["opening"] and b.to_move == me:
                d = classify(b, m, agent)
                d.update(meta, opponent=r["opponent"], game_id=r["game_id"], agent_first=r["agent_first"])
                decs.append(d)
                boards.append(b.copy())
                d["_board"] = boards[-1]
            b.play(m)
        got = dict(win_opps=sum(d["situation"] == "win" for d in decs), missed_wins=sum(d["error"] == "missed_win" for d in decs),
                   block_opps=sum(d["situation"] == "block" for d in decs), missed_blocks=sum(d["error"] == "missed_block" for d in decs),
                   safe_opps=sum(d["situation"] == "trap" for d in decs), blunders=sum(d["error"] == "blunder" for d in decs))
        if any(got[k] != r[k] for k in COUNTERS):
            raise ValueError(f"пересчёт ошибок не совпал со счётчиками партии {meta} {r['opponent']} #{r['game_id']}: {got}")
        cause = None
        if r["result"] == 0.0 and decs:
            last = decs[-1]
            if last["error"] in ("missed_block", "blunder", "missed_win"):
                cause = last["error"]
            elif last["situation"] == "fork":
                fix = fork_preventing_moves(boards[-2], decs[-2]["move"]) if len(decs) > 1 else []
                cause = "fork_2ply" if fix else "fork_deep"
                if fix:  # ход, на котором вилку ещё можно было не допустить
                    decs[-2]["fork_fix"] = fix
            elif last["situation"] == "zugzwang":
                cause = "zugzwang"
            else:
                cause = "other"
            last["loss_cause"] = cause
        games.append(dict(meta, opponent=r["opponent"], game_id=r["game_id"], agent_first=r["agent_first"],
                          result=r["result"], length=r["length"], cause=cause, n_decisions=len(decs)))
        decisions += decs
    return decisions, games


# ============================================================================ статистика
def seed_results(rows_by_seed: dict[int, list[dict]]) -> list[dict]:
    return [dict(records=rows_by_seed[s]) for s in sorted(rows_by_seed)]


def model_stats(rows_by_seed: dict[int, list[dict]], opps: list[str]) -> dict:
    seeds = sorted(rows_by_seed)
    summ = {s: summarize(rows_by_seed[s], n_boot=200) for s in seeds}
    macro = np.array([summ[s]["macro_score"] for s in seeds])
    all_recs = [r for s in seeds for r in rows_by_seed[s]]
    tot = {k: sum(r[k] for r in all_recs) for k in COUNTERS}
    return dict(
        seeds=seeds, n_games=len(all_recs), macro_per_seed=macro.tolist(), macro_mean=float(macro.mean()),
        macro_std=float(macro.std(ddof=1)) if len(macro) > 1 else 0.0,
        macro_ci95=block_bootstrap(result_arrays(seed_results(rows_by_seed), opps)) if len(seeds) else None,
        per_opponent={o: float(np.mean([summ[s]["per_opponent"][o]["score"] for s in seeds])) for o in opps},
        missed_win=tot["missed_wins"] / tot["win_opps"] if tot["win_opps"] else None,
        missed_block=tot["missed_blocks"] / tot["block_opps"] if tot["block_opps"] else None,
        blunder=tot["blunders"] / tot["safe_opps"] if tot["safe_opps"] else None,
        **{f"n_{k}": v for k, v in tot.items()})


def stratum_ci(arr: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    return block_bootstrap({"x": arr}, n_boot, seed)


def rate_ci(groups: dict, n_boot: int = 1000, seed: int = 0) -> tuple[float | None, list[float] | None, int, int]:
    """Доля ошибок с ДИ по бутстрепу партий (ходы одной партии зависимы, поэтому перевыбираются партии)."""
    keys = list(groups)
    num = np.array([groups[k][0] for k in keys], dtype=float)
    den = np.array([groups[k][1] for k in keys], dtype=float)
    n, e = int(den.sum()), int(num.sum())
    if n == 0:
        return None, None, 0, 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    nb, db = num[idx].sum(1), den[idx].sum(1)
    ratios = nb[db > 0] / db[db > 0]
    return e / n, [float(np.quantile(ratios, 0.025)), float(np.quantile(ratios, 0.975))], n, e


def slice_rate(decisions: list[dict], sit: str, key=lambda d: True) -> tuple:
    groups: dict = defaultdict(lambda: [0, 0])
    for d in decisions:
        if d["situation"] == sit and key(d):
            g = groups[(d["seed"], d["opponent"], d["game_id"])]
            g[1] += 1
            g[0] += d["error"] is not None
    return rate_ci(groups)


def phase_of(n: int) -> str:
    for lo, hi, name in PHASES:
        if lo <= n <= hi:
            return name
    raise ValueError(n)


# ============================================================================ отчёт
class Md(list):
    def add(self, *lines: str) -> None:
        self.extend(lines)

    def table(self, header: list[str], rows: list[list], align: str | None = None) -> None:
        self.append("| " + " | ".join(header) + " |")
        self.append("|" + (align or "|".join(["---"] + ["---:"] * (len(header) - 1))) + "|")
        for r in rows:
            self.append("| " + " | ".join(str(x) for x in r) + " |")
        self.append("")


def write_decisions(path: Path, decisions: list[dict]) -> None:
    cols = ["arm", "seed", "opponent", "game_id", "agent_first", "n_pieces", "situation", "action", "move", "correct", "error",
            "gap", "dirs", "crit_col", "created_threat", "blocked_instead", "above_flagged", "under_opp_threat", "loss_cause"] + [f"q{c}" for c in range(COLS)]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for d in decisions:
        if d["situation"] == "quiet" and not d.get("loss_cause"):
            continue
        row = {**d, "correct": " ".join(map(str, d["correct"])), "gap": None if d["gap"] is None else round(d["gap"], 4),
               **{f"q{c}": d["q"][c] for c in range(COLS)}}
        w.writerow(row)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(buf.getvalue().encode())


def report_stage(lay: Layout) -> None:
    reg, r = lay.reg, lay.reg["robustness"]
    sel, ref, extra = lay.selected, lay.reference, r["extra_seeds"]["arm"]
    opps = list(lay.diag["opponents"])
    out, fig_dir = lay.res_root, lay.res_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    G = {c: read_games(lay.games_path(c)) for c in ("diag", "evalsets", "noise", "budget", "openings", "new_opponents")}
    diag_cond = f"seed={lay.diag['seed']}"

    def pick(check: str, condition: str, arm: str) -> dict[int, list[dict]]:
        res: dict[int, list[dict]] = defaultdict(list)
        for row in G[check]:
            if row["condition"] == condition and row["arm"] == arm:
                res[row["seed"]].append(row)
        return dict(res)

    def complete(rows_by_seed: dict, arm: str, split: dict, seeds=None) -> dict:
        seeds = lay.seeds(arm) if seeds is None else seeds
        n = len(split["opponents"]) * split["games_per_opponent"]
        if sorted(rows_by_seed) != sorted(seeds) or any(len(v) != n for v in rows_by_seed.values()):
            raise ValueError(f"неполные партии для {arm}: есть сиды {sorted(rows_by_seed)}, нужны {seeds}")
        for recs in rows_by_seed.values():
            for x in recs:
                if x["agent_first"] != (x["game_id"] % 2 == 0) or x["opening"] != split["opening_plies"]:
                    raise ValueError(f"нарушен протокол сторон или дебюта: {arm}")
        return rows_by_seed

    D = {arm: complete(pick("diag", diag_cond, arm), arm, lay.diag) for arm in (sel, ref, extra)}
    refs = {a: pick("diag", diag_cond, f"ref_{a}")[0] for a in ("random", "tactical", "lookahead")}
    S = {arm: model_stats(D[arm], opps) for arm in D}
    S_ref = {a: model_stats({0: refs[a]}, opps) for a in refs}
    summary: dict = dict(registry=reg, diagnostic=lay.diag, environment=env_info())
    md = Md()

    # ------------------------------------------------------------------ 0. выбранная модель на диагностическом наборе
    md.add("# ДЗ3: автоотчёт (анализ ошибок, срезы, устойчивость)\n",
           "Собран командой `python -m connectx_rl.hw3 --stage report` из сохранённых партий. "
           f"Выбранная модель: `{sel}` (ДЗ2, раунд 2). Диагностический набор: seed {lay.diag['seed']}, "
           f"по {lay.diag['games_per_opponent']} партий с каждым из соперников ({', '.join(OPP_NAMES[o] for o in opps)}), "
           f"{lay.diag['opening_plies']} случайных первых хода, половина партий первым ходом. "
           "Метрика: macro score (1 за победу, 0,5 за ничью, 0 за поражение, среднее по соперникам). "
           "± — стандартное отклонение по запускам обучения, в скобках 95% ДИ (бутстреп по запускам и партиям).\n")
    md.add("## 0. Выбранная модель на диагностическом наборе\n")
    rows = []
    for name, st in [(f"`{sel}` (выбранная, сиды {', '.join(map(str, S[sel]['seeds']))})", S[sel]),
                     (f"`{ref}` (baseline ДЗ1)", S[ref])] + [(f"{OPP_NAMES[a]} (эталон)", S_ref[a]) for a in S_ref]:
        rows.append([name] + [fmt(st["per_opponent"][o]) for o in opps]
                    + [f"**{fmt(st['macro_mean'])}**" + (f" ± {fmt(st['macro_std'])}" if len(st["seeds"]) > 1 else ""), ci_str(st["macro_ci95"]),
                       pct(st["missed_win"]), pct(st["missed_block"]), pct(st["blunder"])])
    md.table(["Агент"] + [OPP_NAMES[o] for o in opps] + ["macro", "95% ДИ", "пропуск победы", "пропуск блока", "подстава"], rows)
    diff = paired_comparison(seed_results(D[sel]), seed_results(D[ref]), opps)
    md.add(f"Разность `{sel}` − `{ref}` на тех же партиях: {fmt(diff['mean'], 3, True)} {ci_str(diff['ci95'], 3, True)}, "
           f"по сидам {', '.join(fmt(v, 3, True) for v in diff['per_seed'])}.\n")
    summary["diag"] = dict(selected=S[sel], reference=S[ref], references=S_ref, selected_minus_reference=diff)

    # ------------------------------------------------------------------ 1. разбор ходов
    agents = {arm: {s: DQNAgent.from_checkpoint(lay.ckpt(arm, s)) for s in lay.seeds(arm)} for arm in (sel, ref)}
    DEC, GAMES = {}, {}
    for arm in (sel, ref):
        DEC[arm], GAMES[arm] = [], []
        for s in lay.seeds(arm):
            d, g = analyze_records(D[arm][s], agents[arm][s], dict(arm=arm, seed=s))
            DEC[arm] += d
            GAMES[arm] += g
    write_decisions(out / "decisions.csv.gz", DEC[sel] + DEC[ref])
    md.add("## 1. Анализ ошибок\n",
           "Все ходы агента в партиях диагностического набора восстановлены и классифицированы. "
           "Пересчитанные счётчики ошибок совпали с записанными во время партий для каждой партии. "
           "Ходы с ошибками и тактическими позициями: [decisions.csv.gz](decisions.csv.gz).\n")

    # 1.1 матрица «ситуация × действие»
    sits = ["win", "block", "fork", "trap", "zugzwang", "quiet"]
    acts = ["win", "block", "safe", "unsafe"]
    mats = {}
    for arm in (sel, ref):
        c = Counter((d["situation"], d["action"]) for d in DEC[arm])
        mats[arm] = np.array([[c[(s_, a_)] for a_ in acts] for s_ in sits])
    md.add("### 1.1 Матрица решений: ситуация × действие\n",
           "Аналог confusion matrix для игры. Строка — какая тактическая ситуация была на доске, столбец — что сделал агент. "
           "Числа — доля ходов в строке, в скобках число ходов.\n")
    for arm in (sel, ref):
        md.add(f"`{arm}`:\n")
        m = mats[arm]
        md.table(["Ситуация", "ходов"] + [ACT_NAMES[a] for a in acts],
                 [[SIT_NAMES[s_], thousands(m[i].sum())] + [f"{pct(m[i, j] / m[i].sum()) if m[i].sum() else '—'} ({m[i, j]})" for j in range(len(acts))]
                  for i, s_ in enumerate(sits)])
    summary["decision_matrix"] = {arm: dict(rows=sits, cols=acts, counts=mats[arm].tolist()) for arm in mats}

    # 1.2 причины поражений
    causes = list(CAUSE_NAMES)
    cause_tab = {}
    for arm in (sel, ref):
        cause_tab[arm] = {o: Counter(g["cause"] for g in GAMES[arm] if g["opponent"] == o and g["cause"]) for o in opps}
    md.add("### 1.2 Причины поражений\n",
           "Для каждой проигранной партии берётся последний ход агента перед победой соперника. "
           "Вилка — у соперника две угрозы сразу, закрыть обе нельзя. Вилка «предотвратима за ход», если на предыдущем ходу у агента "
           "был ход, после которого соперник не мог ни выиграть сразу, ни поставить вилку (перебор на 2 полухода).\n")
    for arm in (sel, ref):
        md.add(f"`{arm}`, доля среди поражений (число поражений):\n")
        rows = []
        for cz in causes:
            rows.append([CAUSE_NAMES[cz]] + [f"{pct(cause_tab[arm][o][cz] / max(1, sum(cause_tab[arm][o].values())))} ({cause_tab[arm][o][cz]})" for o in opps]
                        + [f"{pct(sum(cause_tab[arm][o][cz] for o in opps) / max(1, sum(sum(cause_tab[arm][o].values()) for o in opps)))}"])
        rows.append(["**всего поражений**"] + [str(sum(cause_tab[arm][o].values())) for o in opps] + [str(sum(sum(cause_tab[arm][o].values()) for o in opps))])
        md.table(["Причина"] + [OPP_NAMES[o] for o in opps] + ["все"], rows)
    summary["loss_causes"] = {arm: {o: dict(cause_tab[arm][o]) for o in opps} for arm in cause_tab}

    # 1.3 разбор каждого типа ошибки
    md.add("### 1.3 Типы ошибок: количественные признаки\n")
    E = {}
    for arm in (sel, ref):
        dec = DEC[arm]
        e = {}
        mb = [d for d in dec if d["error"] == "missed_block"]
        bl = [d for d in dec if d["error"] == "blunder"]
        mw = [d for d in dec if d["error"] == "missed_win"]
        okb = [d for d in dec if d["situation"] == "block" and d["error"] is None]
        e["n"] = {k: len(v) for k, v in (("missed_block", mb), ("blunder", bl), ("missed_win", mw))}
        e["blunder_above_flagged"] = float(np.mean([d["above_flagged"] for d in bl])) if bl else None
        e["blunder_created_threat"] = float(np.mean([d["created_threat"] for d in bl])) if bl else None
        e["missed_block_created_threat"] = float(np.mean([d["created_threat"] for d in mb])) if mb else None
        e["missed_win_blocked_instead"] = float(np.mean([d["blocked_instead"] for d in mw])) if mw else None
        wins_all = [d for d in dec if d["situation"] == "win"]
        # у соперника тоже была угроза: пропуск победы в таких позициях против остальных
        wt = [d for d in wins_all if d["opp_threat"]]
        wn = [d for d in wins_all if not d["opp_threat"]]
        e["missed_win_rate_with_opp_threat"] = (sum(d["error"] is not None for d in wt) / len(wt), len(wt)) if wt else None
        e["missed_win_rate_without_opp_threat"] = (sum(d["error"] is not None for d in wn) / len(wn), len(wn)) if wn else None
        # наказание ошибки соперником сразу (по соперникам)
        e["punished"] = {}
        for kind, lst in (("missed_block", mb), ("blunder", bl), ("missed_win", mw)):
            e["punished"][kind] = {o: (float(np.mean([d.get("loss_cause") == kind for d in lst if d["opponent"] == o])) if any(d["opponent"] == o for d in lst) else None,
                                       sum(d["opponent"] == o for d in lst)) for o in opps}
        # «граница»: разница Q лучшего правильного и лучшего неправильного хода
        e["gap"] = {}
        for sit in ("win", "block", "trap"):
            g_err = np.array([d["gap"] for d in dec if d["situation"] == sit and d["error"] and d["gap"] is not None])
            g_ok = np.array([d["gap"] for d in dec if d["situation"] == sit and not d["error"] and d["gap"] is not None])
            e["gap"][sit] = dict(err_median=float(np.median(g_err)) if len(g_err) else None,
                                 ok_median=float(np.median(g_ok)) if len(g_ok) else None,
                                 err_near=float(np.mean(g_err > -0.1)) if len(g_err) else None,
                                 ok_near=float(np.mean(g_ok < 0.1)) if len(g_ok) else None,
                                 n_err=len(g_err), n_ok=len(g_ok))
        e["block_created_threat_ok"] = float(np.mean([_created(d) for d in okb])) if okb else None
        E[arm] = e
    summary["error_features"] = E
    rows = []
    for arm in (sel, ref):
        e = E[arm]
        rows.append([f"`{arm}`", e["n"]["missed_win"], e["n"]["missed_block"], e["n"]["blunder"],
                     pct(e["missed_win_blocked_instead"]), pct(e["missed_block_created_threat"]),
                     pct(e["blunder_above_flagged"]), pct(e["blunder_created_threat"])])
    md.table(["Модель", "пропусков победы", "пропусков блока", "подстав", "пропуск победы: вместо неё закрыл угрозу",
              "пропуск блока: ход создал свою угрозу", "подстава: клетка победы соперника отмечена на входе", "подстава: ход создал свою угрозу"], rows)
    for arm in (sel, ref):
        a, b_ = E[arm]["missed_win_rate_with_opp_threat"], E[arm]["missed_win_rate_without_opp_threat"]
        md.add(f"`{arm}`: пропуск победы, когда у соперника тоже есть угроза: {pct(a[0]) if a else '—'} (позиций {a[1] if a else 0}); "
               f"когда угрозы нет: {pct(b_[0]) if b_ else '—'} (позиций {b_[1] if b_ else 0}).\n")
    md.add("Ошибка, когда прямо над правильной клеткой находится клетка победы соперника (правильный ход «похож» на подставу):\n")
    rows = []
    for arm in (sel, ref):
        E[arm]["under_opp_threat"] = {}
        for sit in ("win", "block"):
            xs = [d for d in DEC[arm] if d["situation"] == sit]
            yes = [d for d in xs if d.get("under_opp_threat")]
            no = [d for d in xs if not d.get("under_opp_threat")]
            ry = sum(d["error"] is not None for d in yes) / len(yes) if yes else None
            rn = sum(d["error"] is not None for d in no) / len(no) if no else None
            E[arm]["under_opp_threat"][sit] = dict(yes=ry, n_yes=len(yes), no=rn, n_no=len(no))
            rows.append([f"`{arm}`", ERR_NAMES[ERR_OF_SIT[sit]], f"{pct(ry)} ({len(yes)})", f"{pct(rn)} ({len(no)})"])
    md.table(["Модель", "Ошибка", "над клеткой — клетка победы соперника", "нет"], rows)
    md.add("Сразу ли соперник наказывает ошибку (доля ошибок, после которых соперник выиграл следующим ходом; в скобках число ошибок):\n")
    rows = []
    for arm in (sel, ref):
        for kind in ("missed_block", "blunder", "missed_win"):
            p = E[arm]["punished"][kind]
            rows.append([f"`{arm}`", ERR_NAMES[kind]] + [f"{pct(p[o][0])} ({p[o][1]})" for o in opps])
    md.table(["Модель", "Ошибка"] + [OPP_NAMES[o] for o in opps], rows)
    md.add("Разность Q лучшего правильного и лучшего неправильного хода (медиана; «у границы» — разность по модулю меньше 0,1):\n")
    rows = []
    for arm in (sel, ref):
        for sit in ("win", "block", "trap"):
            g = E[arm]["gap"][sit]
            rows.append([f"`{arm}`", SIT_NAMES[sit], g["n_ok"], fmt(g["ok_median"]), pct(g["ok_near"]), g["n_err"], fmt(g["err_median"]), pct(g["err_near"])])
    md.table(["Модель", "Ситуация", "верных ходов", "медиана, верные", "верные у границы", "ошибок", "медиана, ошибки", "ошибки у границы"], rows)

    # 1.4 примеры
    examples = choose_examples(DEC[sel])
    md.add("### 1.4 Примеры ошибок выбранной модели\n", "Реальные позиции из диагностического набора. Столбцы 0–6 слева направо, "
           "под доской Q-значения сети по столбцам.\n")
    for title, d in examples:
        md.add(f"**{title}.** Сид {d['seed']}, соперник «{OPP_NAMES[d['opponent']]}», партия {d['game_id']}, "
               f"фишек на доске: {d['n_pieces']}.\n```\n" + example_ascii(d) + "\n```\n")
    summary["examples"] = [dict(title=t, **{k: d[k] for k in ("seed", "opponent", "game_id", "n_pieces", "situation", "action", "move", "correct", "error", "q", "gap")})
                           for t, d in examples]

    # ------------------------------------------------------------------ 2. срезы
    md.add("## 2. Диагностика по срезам\n")
    # 2.1 соперник × сторона
    arrs = {arm: result_arrays(seed_results(D[arm]), opps) for arm in (sel, ref)}
    rows, s1 = [], []
    for o in opps:
        for first in (True, False):
            a, b_ = arrs[sel][(o, first)], arrs[ref][(o, first)]
            ci_a, ci_b = stratum_ci(a), stratum_ci(b_)
            dci = block_bootstrap({"d": a - b_})
            rows.append([OPP_NAMES[o], "первым" if first else "вторым", a.size, f"**{fmt(a.mean())}** {ci_str(ci_a)}",
                         f"{fmt(b_.mean())} {ci_str(ci_b)}", f"{fmt(a.mean() - b_.mean(), 3, True)} {ci_str(dci, 3, True)}"])
            s1.append(dict(opponent=o, first=first, n=int(a.size), selected=float(a.mean()), selected_ci=ci_a,
                           reference=float(b_.mean()), reference_ci=ci_b, diff=float(a.mean() - b_.mean()), diff_ci=dci))
    md.add("### 2.1 Соперник × сторона\n", "Размер группы — число партий (5 сидов × 200 партий). Метрика — средний score.\n")
    md.table(["Соперник", "Сторона", "партий", f"`{sel}`", f"`{ref}`", "разность, 95% ДИ"], rows)
    summary["slice_opponent_side"] = s1

    # 2.2 стадия партии
    md.add("### 2.2 Стадия партии (сколько фишек на доске в момент решения)\n",
           "Размер группы — число позиций, где ошибка была возможна. ДИ — бутстреп по партиям.\n")
    rows, s2 = [], []
    for sit in ("win", "block", "trap"):
        for lo, hi, ph in PHASES:
            cells = [ERR_NAMES[ERR_OF_SIT[sit]], ph]
            rec = dict(error=ERR_OF_SIT[sit], phase=ph)
            for arm in (sel, ref):
                rate, ci, n, e = slice_rate(DEC[arm], sit, lambda d, lo=lo, hi=hi: lo <= d["n_pieces"] <= hi)
                cells += [thousands(n), f"{pct(rate)} [{pct(ci[0]) if ci else '—'}; {pct(ci[1]) if ci else '—'}]"]
                rec[arm] = dict(n=n, errors=e, rate=rate, ci=ci)
            rows.append(cells)
            s2.append(rec)
    md.table(["Ошибка", "Стадия", f"позиций `{sel}`", f"доля `{sel}`", f"позиций `{ref}`", f"доля `{ref}`"], rows)
    summary["slice_phase"] = s2
    late = {o: float(np.mean([d["n_pieces"] >= 18 for d in DEC[sel] if d["opponent"] == o])) for o in opps}
    length = {o: float(np.mean([g["length"] for g in GAMES[sel] if g["opponent"] == o])) for o in opps}
    md.add("Как часто выбранная модель вообще доходит до поздних позиций (доля её ходов при 18 и более фишках; средняя длина партии в полуходах). "
           "Против случайного соперника, единственного соперника в обучении, партии короткие:\n")
    md.table(["Соперник", "доля ходов при ≥ 18 фишках", "средняя длина партии"], [[OPP_NAMES[o], pct(late[o]), fmt(length[o], 1)] for o in opps])
    summary["phase_exposure"] = dict(late_share=late, mean_length=length)

    # 2.3 геометрия угрозы
    md.add("### 2.3 Геометрия: направление линии и столбец\n",
           "Для пропуска блока — линия соперника, которую надо было закрыть; для пропуска победы — своя линия.\n")
    rows, s3 = [], []
    for sit in ("block", "win"):
        for dname in ("вертикаль", "горизонталь", "диагональ", "несколько"):
            rec = dict(error=ERR_OF_SIT[sit], group=dname)
            cells = [ERR_NAMES[ERR_OF_SIT[sit]], dname]
            for arm in (sel, ref):
                rate, ci, n, e = slice_rate(DEC[arm], sit, lambda d, dn=dname: d["dirs"] == dn)
                cells += [thousands(n), f"{pct(rate)} [{pct(ci[0]) if ci else '—'}; {pct(ci[1]) if ci else '—'}]"]
                rec[arm] = dict(n=n, errors=e, rate=rate, ci=ci)
            rows.append(cells)
            s3.append(rec)
        for cg in COL_GROUPS:
            rec = dict(error=ERR_OF_SIT[sit], group=cg)
            cells = [ERR_NAMES[ERR_OF_SIT[sit]], f"столбец: {cg}"]
            for arm in (sel, ref):
                rate, ci, n, e = slice_rate(DEC[arm], sit, lambda d, cg=cg: COL_GROUP.get(d["crit_col"]) == cg)
                cells += [thousands(n), f"{pct(rate)} [{pct(ci[0]) if ci else '—'}; {pct(ci[1]) if ci else '—'}]"]
                rec[arm] = dict(n=n, errors=e, rate=rate, ci=ci)
            rows.append(cells)
            s3.append(rec)
    md.table(["Ошибка", "Группа", f"позиций `{sel}`", f"доля `{sel}`", f"позиций `{ref}`", f"доля `{ref}`"], rows)
    summary["slice_geometry"] = s3

    # 2.4 ошибки по соперникам
    md.add("### 2.4 Ошибки по соперникам\n")
    rows, s4 = [], []
    for sit in ("win", "block", "trap"):
        for o in opps:
            cells = [ERR_NAMES[ERR_OF_SIT[sit]], OPP_NAMES[o]]
            rec = dict(error=ERR_OF_SIT[sit], opponent=o)
            for arm in (sel, ref):
                rate, ci, n, e = slice_rate(DEC[arm], sit, lambda d, o=o: d["opponent"] == o)
                cells += [thousands(n), f"{pct(rate)} [{pct(ci[0]) if ci else '—'}; {pct(ci[1]) if ci else '—'}]"]
                rec[arm] = dict(n=n, errors=e, rate=rate, ci=ci)
            rows.append(cells)
            s4.append(rec)
    md.table(["Ошибка", "Соперник", f"позиций `{sel}`", f"доля `{sel}`", f"позиций `{ref}`", f"доля `{ref}`"], rows)
    summary["slice_opponent_errors"] = s4

    # ------------------------------------------------------------------ 3. устойчивость
    md.add("## 3. Проверки устойчивости\n")
    # R1a: сиды обучения
    all_seeds = {**D[sel], **D[extra]}
    per_seed = {}
    for s, recs in sorted(all_seeds.items()):
        arm = sel if s in D[sel] else extra
        tr = load(lay.run_dir(arm) / f"seed{s}" / "train_summary.json")
        sm = summarize(recs, n_boot=200)
        per_seed[s] = dict(arm=arm, macro=sm["macro_score"], per_opponent={o: sm["per_opponent"][o]["score"] for o in opps},
                           val=tr["best_val_macro"], best_episode=tr["best_episode"],
                           missed_block=_rate(recs, "missed_blocks", "block_opps"), missed_win=_rate(recs, "missed_wins", "win_opps"),
                           blunder=_rate(recs, "blunders", "safe_opps"))
    md.add("### R1. Seed обучения и набор партий\n", "**(а) Десять запусков обучения** (сиды 0–4 из ДЗ2 и новые 5–9, конфиг тот же):\n")
    md.table(["Сид", "откуда", "лучшая валидация", "эпизод", "macro"] + [OPP_NAMES[o] for o in opps] + ["пропуск победы", "пропуск блока", "подстава"],
             [[s, "ДЗ2" if v["arm"] == sel else "ДЗ3", fmt(v["val"]), thousands(v["best_episode"]), f"**{fmt(v['macro'])}**"]
              + [fmt(v["per_opponent"][o]) for o in opps] + [pct(v["missed_win"]), pct(v["missed_block"]), pct(v["blunder"])]
              for s, v in per_seed.items()])
    m_old = np.array([per_seed[s]["macro"] for s in D[sel]])
    m_new = np.array([per_seed[s]["macro"] for s in D[extra]])
    m_all = np.concatenate([m_old, m_new])
    base_seeds = np.array(S[ref]["macro_per_seed"])
    st10 = model_stats(all_seeds, opps)
    r1a = dict(old_mean=float(m_old.mean()), old_std=float(m_old.std(ddof=1)), new_mean=float(m_new.mean()),
               new_std=float(m_new.std(ddof=1)) if len(m_new) > 1 else 0.0, all_mean=float(m_all.mean()),
               all_std=float(m_all.std(ddof=1)), all_min=float(m_all.min()), all_max=float(m_all.max()), all_ci95=st10["macro_ci95"],
               baseline_max=float(base_seeds.max()), baseline_mean=float(base_seeds.mean()),
               n_above_baseline_max=int((m_all > base_seeds.max()).sum()), per_seed=per_seed)
    md.add(f"Сиды 0–4: {fmt(r1a['old_mean'])} ± {fmt(r1a['old_std'])}; сиды 5–9: {fmt(r1a['new_mean'])} ± {fmt(r1a['new_std'])}; "
           f"все 10: {fmt(r1a['all_mean'])} ± {fmt(r1a['all_std'])} {ci_str(r1a['all_ci95'])}, от {fmt(r1a['all_min'])} до {fmt(r1a['all_max'])}. "
           f"Baseline на том же наборе: {fmt(r1a['baseline_mean'])}, лучший сид {fmt(r1a['baseline_max'])}. "
           f"Запусков выше лучшего сида baseline: {r1a['n_above_baseline_max']} из {len(m_all)}.\n")
    # R1b: наборы партий
    sets = list(r["eval_sets"])
    M = {}
    for arm in (sel, ref):
        M[arm] = {}
        for es in sets:
            if es == HW2_TEST_SEED and not lay.smoke:
                M[arm][es] = load_hw2_test(lay, arm)
            elif es == lay.diag["seed"]:
                M[arm][es] = D[arm]
            else:
                M[arm][es] = complete(pick("evalsets", f"seed={es}", arm), arm, {**lay.diag, "seed": es})
    sets = [es for es in sets if es in M[sel]]
    mat = {arm: np.array([[summarize(M[arm][es][s], n_boot=50)["macro_score"] for es in sets] for s in lay.seeds(arm)]) for arm in M}
    diffs_es = {es: paired_comparison(seed_results(M[sel][es]), seed_results(M[ref][es]), opps) for es in sets}
    md.add("**(б) Те же пять моделей на шести независимых наборах партий** (протокол тот же, другой seed; 4000 — тест ДЗ2, "
           f"{lay.diag['seed']} — диагностический):\n")
    md.table(["Модель", "Сид обучения"] + [f"набор {es}" for es in sets] + ["std по наборам"],
             [[f"`{arm}`", s] + [fmt(v) for v in mat[arm][i]] + [fmt(mat[arm][i].std(ddof=1))]
              for arm in (sel, ref) for i, s in enumerate(lay.seeds(arm))]
             + [[f"`{arm}`", "среднее"] + [f"**{fmt(v)}**" for v in mat[arm].mean(0)] + [fmt(mat[arm].mean(0).std(ddof=1))] for arm in (sel, ref)]
             + [["Разность", "95% ДИ"] + [f"{fmt(diffs_es[es]['mean'], 3, True)} {ci_str(diffs_es[es]['ci95'], 3, True)}" for es in sets] + [""]])
    r1b = dict(sets=sets, matrix={arm: mat[arm].tolist() for arm in mat},
               std_over_sets_within_model={arm: float(np.mean(mat[arm].std(1, ddof=1))) for arm in mat},
               std_over_models_within_set={arm: float(np.mean(mat[arm].std(0, ddof=1))) for arm in mat},
               diffs={str(es): diffs_es[es] for es in sets})
    md.add(f"Средний разброс между наборами при фиксированной модели: {fmt(r1b['std_over_sets_within_model'][sel])}; "
           f"между моделями (сидами обучения) на фиксированном наборе: {fmt(r1b['std_over_models_within_set'][sel])}.\n")
    summary["R1"] = dict(seeds=r1a, eval_sets=r1b)

    # R2: шум
    nz = r["noise"]
    groups = list(nz["channels"])
    R2 = {}
    clean = {sel: D[sel], ref: D[ref]}
    curves = [(sel, g) for g in groups] + [(ref, "all")]
    for arm, g in curves:
        R2[(arm, g)] = []
        for sigma in nz["sigmas"]:
            recs = clean[arm] if sigma == 0 else complete(pick("noise", noise_condition(g, sigma), arm), arm, lay.diag)
            st = model_stats(recs, opps)
            pc = paired_comparison(seed_results(recs), seed_results(clean[arm]), opps) if sigma > 0 else None
            R2[(arm, g)].append(dict(sigma=sigma, stats=st, diff_vs_clean=pc))
    md.add("### R2. Гауссовский шум на входе сети\n",
           "К входным плоскостям во время игры добавляется шум N(0, σ²); модель не переобучается. Шум берётся из отдельного "
           "генератора агента, поэтому дебют и ходы соперника те же, что без шума, и сравнение парное. Значения на входе — 0 или 1.\n")
    gname = {"all": "все плоскости", "pieces": "только фишки", "threats": "только признаки угроз"}
    rows = []
    for (arm, g), pts in R2.items():
        for p in pts:
            st, pc = p["stats"], p["diff_vs_clean"]
            rows.append([f"`{arm}`", gname[g] + (" (2 плоскости)" if arm == ref else ""), fmt(p["sigma"], 2), f"**{fmt(st['macro_mean'])}** ± {fmt(st['macro_std'])}",
                         f"{fmt(pc['mean'], 3, True)} {ci_str(pc['ci95'], 3, True)}" if pc else "—",
                         fmt(st["per_opponent"]["random"]), fmt(st["per_opponent"]["tactical"]), pct(st["missed_win"]), pct(st["missed_block"]), pct(st["blunder"])])
    md.table(["Модель", "Шум на", "σ", "macro", "разность с σ = 0, 95% ДИ", "случайный", "тактик", "пропуск победы", "пропуск блока", "подстава"], rows)
    summary["R2"] = {f"{arm}|{g}": pts for (arm, g), pts in R2.items()}

    # R3: бюджет
    R3 = [dict(arm=sel, fraction=1.0, schedule="scaled", stats=S[sel], diff=None, val=float(np.mean([per_seed[s]["val"] for s in D[sel]])),
               best_episode=float(np.mean([per_seed[s]["best_episode"] for s in D[sel]])), episodes=lay.base["train"]["episodes"])]
    bseeds = list(r["budget_seeds"])
    sel_b = {s: D[sel][s] for s in bseeds if s in D[sel]}
    for b in r["budget"]:
        recs = complete(pick("budget", b["arm"], b["arm"]), b["arm"], lay.diag)
        trs = [load(lay.run_dir(b["arm"]) / f"seed{s}" / "train_summary.json") for s in sorted(recs)]
        R3.append(dict(arm=b["arm"], fraction=b["fraction"], schedule=b["schedule"], stats=model_stats(recs, opps),
                       diff=paired_comparison(seed_results(recs), seed_results(sel_b), opps) if sorted(recs) == sorted(sel_b) else None,
                       val=float(np.mean([t["best_val_macro"] for t in trs])), best_episode=float(np.mean([t["best_episode"] for t in trs])),
                       episodes=lay.train_cfgs[b["arm"]]["train"]["episodes"]))
    md.add("### R3. Сокращение обучения: 100%, 50%, 20% партий\n",
           "Те же сиды обучения 0–4, та же валидация (seed 1000) для выбора чекпойнта, тот же диагностический набор. "
           "Основной вариант — «как в конфиге»: меняется только число партий, ε убывает за 30 000 партий, как в конфиге (один фактор). "
           "Дополнительный — «масштаб.»: расписание ε сжато вместе с бюджетом (ε доходит до 0,05 к середине обучения); "
           "он меняет два ключа и нужен, чтобы отделить эффект объёма опыта от эффекта случайных ходов.\n")
    md.table(["Плечо", "доля партий", "партий", "расписание ε", "лучшая валидация", "эпизод лучшего", "macro", "разность со 100%, 95% ДИ",
              "случайный", "тактик", "пропуск победы", "пропуск блока", "подстава"],
             [[f"`{x['arm']}`", f"{int(100 * x['fraction'])}%", thousands(x["episodes"]), "как в конфиге" if x["fraction"] == 1.0 else ("масштаб. (доп.)" if x["schedule"] == "scaled" else "как в конфиге (осн.)"),
               fmt(x["val"]), thousands(x["best_episode"]), f"**{fmt(x['stats']['macro_mean'])}** ± {fmt(x['stats']['macro_std'])}",
               f"{fmt(x['diff']['mean'], 3, True)} {ci_str(x['diff']['ci95'], 3, True)}" if x["diff"] else "—",
               fmt(x["stats"]["per_opponent"]["random"]), fmt(x["stats"]["per_opponent"]["tactical"]),
               pct(x["stats"]["missed_win"]), pct(x["stats"]["missed_block"]), pct(x["stats"]["blunder"])] for x in R3])
    summary["R3"] = R3

    # R4: дебют и новые соперники
    R4a = []
    for k in r["openings"]:
        sp = {**lay.diag, "opening_plies": k}
        recs = {arm: (D[arm] if k == lay.diag["opening_plies"] else complete(pick("openings", f"opening={k}", arm), arm, sp)) for arm in (sel, ref)}
        R4a.append(dict(opening=k, selected=model_stats(recs[sel], opps), reference=model_stats(recs[ref], opps),
                        diff=paired_comparison(seed_results(recs[sel]), seed_results(recs[ref]), opps)))
    md.add("### R4. Сдвиг условий игры без переобучения\n", "**(а) Длина случайного дебюта** (сколько первых полуходов делается случайно):\n")
    md.table(["Случайных полуходов", f"`{sel}`", f"`{ref}`", "разность, 95% ДИ", f"`{sel}`: случайный", f"`{sel}`: тактик", f"`{sel}`: пропуск блока"],
             [[x["opening"], f"**{fmt(x['selected']['macro_mean'])}** ± {fmt(x['selected']['macro_std'])}", f"{fmt(x['reference']['macro_mean'])} ± {fmt(x['reference']['macro_std'])}",
               f"{fmt(x['diff']['mean'], 3, True)} {ci_str(x['diff']['ci95'], 3, True)}", fmt(x["selected"]["per_opponent"]["random"]),
               fmt(x["selected"]["per_opponent"]["tactical"]), pct(x["selected"]["missed_block"])] for x in R4a])
    new_opps = list(r["new_opponents"])
    new_split = {**lay.diag, "opponents": new_opps}
    NO = {arm: complete(pick("new_opponents", "new", arm), arm, new_split) for arm in (sel, ref)}
    NO_ref = {a: pick("new_opponents", "new", f"ref_{a}")[0] for a in ("tactical", "lookahead")}
    nst = {arm: model_stats(NO[arm], new_opps) for arm in NO}
    nst_ref = {a: model_stats({0: NO_ref[a]}, new_opps) for a in NO_ref}
    md.add("**(б) Соперники, которых не было ни в обучении, ни в валидации, ни в тесте ДЗ2** (перебор на 1, 2 и 4 хода; "
           "поиск на 3 хода из диагностического набора добавлен для полноты шкалы):\n")
    ladder = sorted(new_opps + ["lookahead"], key=lambda o: int(o[len("lookahead"):] or 3) if o.startswith("lookahead") else 99)
    def ladder_val(st_new, st_diag, o):  # noqa: E306
        return st_diag["per_opponent"][o] if o == "lookahead" else st_new["per_opponent"][o]
    rows = []
    for name, stn, std_ in ([(f"`{sel}`", nst[sel], S[sel]), (f"`{ref}`", nst[ref], S[ref])]
                            + [(f"{OPP_NAMES[a]} (эталон)", nst_ref[a], S_ref[a]) for a in ("tactical", "lookahead")]):
        rows.append([name] + [fmt(ladder_val(stn, std_, o)) for o in ladder] + [pct(stn["missed_block"]), pct(stn["blunder"])])
    md.table(["Агент"] + [OPP_NAMES[o] for o in ladder] + ["пропуск блока (новые соперники)", "подстава (новые соперники)"], rows)
    summary["R4"] = dict(openings=R4a, new_opponents=dict(stats=nst, references=nst_ref, ladder=ladder))

    dump_json(_jsonable(summary), out / "summary.json")
    write_tables(out, summary, lay, opps)
    (out / "report.md").write_text("\n".join(md) + "\n")
    make_figures(lay, fig_dir, opps, DEC, GAMES, cause_tab, mats, examples, s1, s2, s3, per_seed, r1b, R2, R3, R4a, nst, nst_ref, S, S_ref, sel, ref, ladder)
    print(f"report: {out / 'report.md'}")


def _created(d: dict) -> bool:
    return bool(d.get("created_threat"))


def _rate(recs: list[dict], num: str, den: str) -> float | None:
    n = sum(x[den] for x in recs)
    return sum(x[num] for x in recs) / n if n else None


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def write_tables(out: Path, summary: dict, lay: Layout, opps: list[str]) -> None:
    sel, ref = lay.selected, lay.reference
    rows = []
    for rec in summary["slice_opponent_side"]:
        rows.append(dict(slice="opponent_side", group=f"{rec['opponent']}|{'first' if rec['first'] else 'second'}", metric="score", n=rec["n"],
                         selected=round(rec["selected"], 4), selected_ci_lo=round(rec["selected_ci"][0], 4), selected_ci_hi=round(rec["selected_ci"][1], 4),
                         reference=round(rec["reference"], 4), reference_n=rec["n"], diff=round(rec["diff"], 4)))
    for key, sl in (("slice_phase", "phase"), ("slice_geometry", "geometry"), ("slice_opponent_errors", "opponent")):
        for rec in summary[key]:
            g = rec.get("phase") or rec.get("group") or rec.get("opponent")
            a, b = rec[sel], rec[ref]
            rows.append(dict(slice=sl, group=g, metric=rec["error"], n=a["n"], selected=None if a["rate"] is None else round(a["rate"], 4),
                             selected_ci_lo=None if a["ci"] is None else round(a["ci"][0], 4), selected_ci_hi=None if a["ci"] is None else round(a["ci"][1], 4),
                             reference=None if b["rate"] is None else round(b["rate"], 4), reference_n=b["n"],
                             diff=None if a["rate"] is None or b["rate"] is None else round(a["rate"] - b["rate"], 4)))
    write_csv(out / "slices.csv", rows)
    rob = []
    for s, v in summary["R1"]["seeds"]["per_seed"].items():
        rob.append(dict(check="R1_train_seed", condition=f"seed={s}", arm=v["arm"], macro=round(v["macro"], 4), macro_std=None, diff=None, diff_ci_lo=None, diff_ci_hi=None))
    r1b = summary["R1"]["eval_sets"]
    for j, es in enumerate(r1b["sets"]):
        for arm in (sel, ref):
            col = [row[j] for row in r1b["matrix"][arm]]
            d = r1b["diffs"][str(es)] if arm == sel else None
            rob.append(dict(check="R1_eval_set", condition=f"seed={es}", arm=arm, macro=round(float(np.mean(col)), 4), macro_std=round(float(np.std(col, ddof=1)), 4),
                            diff=None if d is None else round(d["mean"], 4), diff_ci_lo=None if d is None else round(d["ci95"][0], 4),
                            diff_ci_hi=None if d is None else round(d["ci95"][1], 4)))
    for key, pts in summary["R2"].items():
        arm, g = key.split("|")
        for p in pts:
            d = p["diff_vs_clean"]
            rob.append(dict(check="R2_noise", condition=noise_condition(g, p["sigma"]), arm=arm, macro=round(p["stats"]["macro_mean"], 4),
                            macro_std=round(p["stats"]["macro_std"], 4), diff=None if d is None else round(d["mean"], 4),
                            diff_ci_lo=None if d is None else round(d["ci95"][0], 4), diff_ci_hi=None if d is None else round(d["ci95"][1], 4)))
    for x in summary["R3"]:
        d = x["diff"]
        rob.append(dict(check="R3_budget", condition=f"{int(100 * x['fraction'])}%|{x['schedule']}", arm=x["arm"], macro=round(x["stats"]["macro_mean"], 4),
                        macro_std=round(x["stats"]["macro_std"], 4), diff=None if d is None else round(d["mean"], 4),
                        diff_ci_lo=None if d is None else round(d["ci95"][0], 4), diff_ci_hi=None if d is None else round(d["ci95"][1], 4)))
    for x in summary["R4"]["openings"]:
        for arm, key in ((sel, "selected"), (ref, "reference")):
            d = x["diff"] if arm == sel else None
            rob.append(dict(check="R4_opening", condition=f"opening={x['opening']}", arm=arm, macro=round(x[key]["macro_mean"], 4),
                            macro_std=round(x[key]["macro_std"], 4), diff=None if d is None else round(d["mean"], 4),
                            diff_ci_lo=None if d is None else round(d["ci95"][0], 4), diff_ci_hi=None if d is None else round(d["ci95"][1], 4)))
    write_csv(out / "robustness.csv", rob)


# ============================================================================ примеры
def choose_examples(dec: list[dict]) -> list[tuple[str, dict]]:
    """Детерминированный выбор: по одному-два типичных примера на тип ошибки (первые по сиду, сопернику, партии)."""
    order = {"random": 0, "tactical": 1, "kaggle_negamax": 2, "lookahead": 3}
    key = lambda d: (d["seed"], order.get(d["opponent"], 9), d["game_id"], d["n_pieces"])  # noqa: E731
    out = []

    def first(title, cond):
        cands = sorted((d for d in dec if cond(d)), key=key)
        if cands:
            out.append((title, cands[0]))

    first("E1. Незакрытая угроза: агент строит свою", lambda d: d["error"] == "missed_block" and d["created_threat"] and d["opponent"] != "random")
    first("E1. Незакрытая угроза: диагональ", lambda d: d["error"] == "missed_block" and d["dirs"] == "диагональ" and d["opponent"] != "random")
    first("E2. Подстава под «висящую» угрозу", lambda d: d["error"] == "blunder" and d["opponent"] == "tactical")
    first("E2. Подстава под «висящую» угрозу (вторая)", lambda d: d["error"] == "blunder" and d["opponent"] == "kaggle_negamax" and d["dirs"] == "горизонталь")
    first("E3. Пропущенная победа: закрыл угрозу вместо победы", lambda d: d["error"] == "missed_win" and d["blocked_instead"])
    first("E3. Пропущенная победа: нет угрозы соперника", lambda d: d["error"] == "missed_win" and not d["blocked_instead"])
    first("E4. Ход, после которого соперник ставит вилку", lambda d: bool(d.get("fork_fix")) and d["opponent"] == "lookahead")
    return [(t, {**d, "correct": d["fork_fix"]} if d.get("fork_fix") else d) for t, d in out]


def example_ascii(d: dict) -> str:
    b = d["_board"]
    txt = board_ascii(b.to_kaggle_board(), d["move"], d["correct"], b.to_move + 1)
    q = " ".join(("  —" if c not in d["legal"] else f"{v:+.2f}".replace(".", ",")) for c, v in enumerate(d["q"]))
    return txt + f"\nQ по столбцам 0..6: {q}"


# ============================================================================ графики
def make_figures(lay, fig_dir, opps, DEC, GAMES, cause_tab, mats, examples, s1, s2, s3, per_seed, r1b, R2, R3, R4a, nst, nst_ref, S, S_ref, sel, ref, ladder):
    plotting.setup()
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrow, Rectangle

    C_SEL, C_REF, C_T = plotting.SERIES[1], plotting.SERIES[0], plotting.TEXT2
    sits = ["win", "block", "fork", "trap", "zugzwang", "quiet"]
    acts = ["win", "block", "safe", "unsafe"]

    # 1. матрица решений
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, arm in zip(axes, (ref, sel)):
        m = mats[arm].astype(float)
        frac = m / np.maximum(1, m.sum(1, keepdims=True))
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.grid(False)
        for i in range(len(sits)):
            for j in range(len(acts)):
                if m[i].sum():
                    ax.text(j, i, f"{100 * frac[i, j]:.0f}%\n({int(m[i, j])})", ha="center", va="center", fontsize=8,
                            color="white" if frac[i, j] > 0.6 else plotting.TEXT)
        ax.set_xticks(range(len(acts)), [ACT_NAMES[a].replace(" ", "\n", 1) for a in acts], fontsize=8)
        ax.set_yticks(range(len(sits)), [SIT_NAMES[s] for s in sits], fontsize=8)
        ax.set_title(f"{arm}")
    fig.suptitle("Матрица решений: ситуация на доске (строки) × действие агента (столбцы), доля в строке", fontweight="bold")
    plotting.save(fig, fig_dir / "decision_matrix.png")

    # 2. причины поражений
    causes = list(CAUSE_NAMES)
    colors = dict(zip(causes, [plotting.SERIES[i] for i in (7, 1, 3, 6, 4, 0, 2)]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, arm in zip(axes, (ref, sel)):
        left = np.zeros(len(opps))
        tot = np.array([max(1, sum(cause_tab[arm][o].values())) for o in opps])
        for cz in causes:
            v = np.array([cause_tab[arm][o][cz] for o in opps]) / tot
            ax.barh(range(len(opps)), v, left=left, color=colors[cz], label=CAUSE_NAMES[cz])
            left += v
        for i, o in enumerate(opps):
            ax.text(1.01, i, f"{sum(cause_tab[arm][o].values())}", va="center", fontsize=8, color=C_T)
        ax.set_yticks(range(len(opps)), [OPP_NAMES[o] for o in opps])
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("доля среди поражений (справа — число поражений)")
        ax.set_title(arm)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.suptitle("Почему агент проигрывает: последний ход агента перед победой соперника", fontweight="bold")
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.legend(handles, labels_, fontsize=8, loc="lower center", ncol=4)
    fig.savefig(fig_dir / "loss_causes.png", dpi=130)
    plt.close(fig)

    # 3. примеры ошибок
    n = len(examples)
    ncol = 4 if n > 4 else n
    nrow = -(-n // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 4.6 * nrow), squeeze=False)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax, (title, d) in zip(axes.ravel(), examples):
        draw_board(ax, d, Circle, Rectangle, FancyArrow)
        ax.set_title(title.split(". ", 1)[0] + ". " + title.split(". ", 1)[1].replace(": ", ":\n"), fontsize=9)
    fig.suptitle("Примеры ошибок выбранной модели (X — красные, O — жёлтые; пунктир — ход агента, ▲ — правильные ходы, × — клетка победы соперника)",
                 fontweight="bold", fontsize=10)
    plotting.save(fig, fig_dir / "error_examples.png")

    # 4. разность Q у границы
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, sit in zip(axes, ("win", "block", "trap")):
        for arm, color in ((ref, C_REF), (sel, C_SEL)):
            g = np.array([d["gap"] for d in DEC[arm] if d["situation"] == sit and d["gap"] is not None])
            ax.hist(np.clip(g, -1, 1), bins=np.linspace(-1, 1, 41), color=color, alpha=0.55, label=f"{arm} (n={len(g)})", density=True)
        ax.axvline(0, color=plotting.TEXT, lw=1)
        ax.set_title(SIT_NAMES[sit])
        ax.set_xlabel("Q(лучший правильный) − Q(лучший неправильный)\n< 0 — ошибка")
    axes[0].set_ylabel("плотность")
    axes[0].legend(fontsize=8)
    fig.suptitle("Насколько уверенно сеть отделяет правильный ход от неправильного", fontweight="bold")
    plotting.save(fig, fig_dir / "q_gap.png")

    # 5. срез соперник × сторона
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = [f"{OPP_NAMES[x['opponent']]}\n{'первым' if x['first'] else 'вторым'}" for x in s1]
    xs = np.arange(len(s1))
    for off, key, color, name in ((-0.2, "reference", C_REF, ref), (0.2, "selected", C_SEL, sel)):
        v = np.array([x[key] for x in s1])
        ci = np.array([x[key + "_ci"] for x in s1])
        ax.bar(xs + off, v, width=0.38, color=color, label=name, yerr=[v - ci[:, 0], ci[:, 1] - v], capsize=2, error_kw=dict(ecolor=C_T, lw=1))
    ax.set_xticks(xs, labels, fontsize=8)
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Срез «соперник × сторона» на диагностическом наборе (усы — 95% ДИ)")
    plotting.save(fig, fig_dir / "slice_opponent_side.png")

    # 6. срез стадии
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, err in zip(axes, ("missed_win", "missed_block", "blunder")):
        recs = [x for x in s2 if x["error"] == err]
        xs = np.arange(len(recs))
        for arm, color, off in ((ref, C_REF, -0.06), (sel, C_SEL, 0.06)):
            v = np.array([np.nan if x[arm]["rate"] is None else x[arm]["rate"] for x in recs])
            lo = np.array([np.nan if x[arm]["ci"] is None else x[arm]["ci"][0] for x in recs])
            hi = np.array([np.nan if x[arm]["ci"] is None else x[arm]["ci"][1] for x in recs])
            ax.errorbar(xs + off, v, yerr=[v - lo, hi - v], marker="o", color=color, capsize=3, label=arm)
            for i, x in enumerate(recs):
                if arm == sel:
                    ax.text(i, -0.07, f"n={x[arm]['n']}", ha="center", fontsize=7, color=C_T)
        ax.set_xticks(xs, [x["phase"].replace(" ", "\n", 1) for x in recs], fontsize=8)
        ax.set_title(ERR_NAMES[err])
        ax.set_ylim(-0.1, 1)
    axes[0].set_ylabel("доля ошибок")
    axes[0].legend(fontsize=8)
    fig.suptitle("Срез по стадии партии: доля ошибок среди позиций, где ошибка возможна (усы — 95% ДИ, n — позиций у выбранной модели)", fontweight="bold", fontsize=10)
    plotting.save(fig, fig_dir / "slice_phase.png")

    # 7. срез геометрии
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, err in zip(axes, ("missed_block", "missed_win")):
        recs = [x for x in s3 if x["error"] == err and x[sel]["n"] > 0]
        xs = np.arange(len(recs))
        for arm, color, off in ((ref, C_REF, -0.2), (sel, C_SEL, 0.2)):
            v = np.array([x[arm]["rate"] or 0 for x in recs])
            lo = np.array([x[arm]["ci"][0] if x[arm]["ci"] else 0 for x in recs])
            hi = np.array([x[arm]["ci"][1] if x[arm]["ci"] else 0 for x in recs])
            ax.bar(xs + off, v, width=0.38, color=color, yerr=[v - lo, hi - v], capsize=2, error_kw=dict(ecolor=C_T, lw=1), label=arm)
        for i, x in enumerate(recs):
            ax.text(i, 1.01, f"n={x[sel]['n']}", ha="center", fontsize=7, color=C_T)
        ax.set_xticks(xs, [x["group"].replace(" (", "\n(") for x in recs], fontsize=8)
        ax.set_title(ERR_NAMES[err])
        ax.set_ylim(0, 1.08)
    axes[0].set_ylabel("доля ошибок")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Срез по геометрии: направление линии и столбец критической клетки (усы — 95% ДИ)", fontweight="bold")
    plotting.save(fig, fig_dir / "slice_geometry.png")

    # 8. R1
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1, 1.3]))
    ax = axes[0]
    seeds = sorted(per_seed, key=int)
    v = [per_seed[s]["macro"] for s in seeds]
    cols = [C_SEL if per_seed[s]["arm"] == sel else plotting.SERIES[3] for s in seeds]
    ax.scatter(range(len(seeds)), v, c=cols, s=40, zorder=3)
    base = S[ref]["macro_per_seed"]
    ax.axhspan(min(base), max(base), color=C_REF, alpha=0.15, lw=0)
    ax.axhline(np.mean(base), color=C_REF, lw=1, ls="--")
    ax.text(len(seeds) - 0.5, max(base) + 0.004, "baseline: диапазон 5 сидов", color=C_REF, fontsize=8, ha="right")
    ax.axhline(S_ref["tactical"]["macro_mean"], color=C_T, lw=1, ls=":")
    ax.text(len(seeds) - 0.5, S_ref["tactical"]["macro_mean"] + 0.004, "эталон тактик", color=C_T, fontsize=8, ha="right")
    ax.set_xticks(range(len(seeds)), [f"{s}" for s in seeds])
    ax.set_xlabel("сид обучения (оранжевые — ДЗ2, жёлтые — новые в ДЗ3)")
    ax.set_ylabel("macro score, диагностический набор")
    ax.set_title("(а) Десять запусков обучения")
    ax = axes[1]
    sets = r1b["sets"]
    for arm, color in ((ref, C_REF), (sel, C_SEL)):
        mm = np.array(r1b["matrix"][arm])
        for row in mm:
            ax.plot(range(len(sets)), row, color=color, alpha=0.3, lw=1)
        ax.plot(range(len(sets)), mm.mean(0), color=color, lw=2.5, marker="o", label=f"{arm}: среднее 5 сидов")
    ax.set_xticks(range(len(sets)), [f"{s}" + ("\n(тест ДЗ2)" if s == HW2_TEST_SEED else "\n(диагн.)" if s == lay.diag["seed"] else "") for s in sets], fontsize=8)
    ax.set_xlabel("seed набора партий")
    ax.set_title("(б) Те же модели на разных наборах партий")
    ax.legend(fontsize=8)
    plotting.save(fig, fig_dir / "r1_seeds.png")

    # 9. R2
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9))
    styles = {(sel, "all"): (C_SEL, "-", f"{sel}: все плоскости"), (sel, "pieces"): (plotting.SERIES[3], "--", f"{sel}: только фишки"),
              (sel, "threats"): (plotting.SERIES[2], "-.", f"{sel}: только угрозы"), (ref, "all"): (C_REF, "-", f"{ref}: все (2) плоскости")}
    for key, pts in R2.items():
        color, ls, label = styles[key]
        sig = [p["sigma"] for p in pts]
        m = np.array([p["stats"]["macro_mean"] for p in pts])
        lo = np.array([p["stats"]["macro_ci95"][0] for p in pts])
        hi = np.array([p["stats"]["macro_ci95"][1] for p in pts])
        axes[0].plot(sig, m, color=color, ls=ls, marker="o", label=label)
        axes[0].fill_between(sig, lo, hi, color=color, alpha=0.12, lw=0)
        mb = [p["stats"]["missed_block"] for p in pts]
        axes[1].plot(sig, mb, color=color, ls=ls, marker="o", label=label)
    axes[0].axhline(S_ref["tactical"]["macro_mean"], color=C_T, lw=1, ls=":")
    axes[0].axhline(S_ref["random"]["macro_mean"], color=C_T, lw=1, ls=":")
    axes[0].text(max(sig), S_ref["tactical"]["macro_mean"] + 0.005, "эталон тактик", ha="right", fontsize=8, color=C_T)
    axes[0].text(max(sig), S_ref["random"]["macro_mean"] + 0.005, "эталон случайный", ha="right", fontsize=8, color=C_T)
    axes[0].set_xlabel("σ гауссовского шума на входе")
    axes[0].set_ylabel("macro score (полоса — 95% ДИ)")
    axes[0].set_title("macro score")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("σ гауссовского шума на входе")
    axes[1].set_ylabel("доля пропущенных блоков")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("пропуск блока")
    fig.suptitle("R2. Устойчивость к шуму на входе (модель не переобучается)", fontweight="bold")
    plotting.save(fig, fig_dir / "r2_noise.png")

    # 10. R3
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for sched, color, label in (("fixed", C_SEL, "основной: меняется только число партий"), ("scaled", plotting.SERIES[3], "дополнительный: ε сжато с бюджетом")):
        pts = sorted([x for x in R3 if x["schedule"] == sched or x["fraction"] == 1.0], key=lambda x: x["fraction"])
        fr = [100 * x["fraction"] for x in pts]
        m = np.array([x["stats"]["macro_mean"] for x in pts])
        lo = np.array([x["stats"]["macro_ci95"][0] for x in pts])
        hi = np.array([x["stats"]["macro_ci95"][1] for x in pts])
        axes[0].errorbar(fr, m, yerr=[m - lo, hi - m], color=color, marker="o", capsize=4, label=label)
        for i, x in enumerate(pts):
            axes[0].scatter(np.full(len(x["stats"]["macro_per_seed"]), fr[i]) + (2 if sched == "fixed" else -2), x["stats"]["macro_per_seed"], color=color, s=12, alpha=0.5)
        axes[1].plot(fr, [x["stats"]["missed_block"] for x in pts], color=color, marker="o", label=f"пропуск блока, {label}")
        axes[1].plot(fr, [x["stats"]["missed_win"] for x in pts], color=color, marker="s", ls="--", label=f"пропуск победы, {label}")
    axes[0].axhline(S[ref]["macro_mean"], color=C_REF, lw=1, ls="--")
    axes[0].text(20, S[ref]["macro_mean"] + 0.004, "baseline, 100%", color=C_REF, fontsize=8)
    axes[0].set_xticks([20, 50, 100])
    axes[0].set_xlabel("доля партий обучения, %")
    axes[0].set_ylabel("macro score (усы — 95% ДИ, точки — сиды)")
    axes[0].legend(fontsize=8, loc="center right")
    axes[1].set_xticks([20, 50, 100])
    axes[1].set_xlabel("доля партий обучения, %")
    axes[1].set_ylabel("доля ошибок")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=7)
    fig.suptitle("R3. Сокращение обучения (та же валидация и тот же диагностический набор)", fontweight="bold")
    plotting.save(fig, fig_dir / "r3_budget.png")

    # 11. R4
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    ks = [x["opening"] for x in R4a]
    for key, color, name in (("reference", C_REF, ref), ("selected", C_SEL, sel)):
        m = np.array([x[key]["macro_mean"] for x in R4a])
        lo = np.array([x[key]["macro_ci95"][0] for x in R4a])
        hi = np.array([x[key]["macro_ci95"][1] for x in R4a])
        axes[0].errorbar(ks, m, yerr=[m - lo, hi - m], color=color, marker="o", capsize=4, label=name)
    axes[0].axvline(lay.diag["opening_plies"], color=C_T, lw=1, ls=":")
    axes[0].text(lay.diag["opening_plies"] + 0.1, axes[0].get_ylim()[1] * 0.98, "как в тесте", fontsize=8, color=C_T, va="top")
    axes[0].set_xlabel("случайных полуходов в начале партии")
    axes[0].set_ylabel("macro score (усы — 95% ДИ)")
    axes[0].set_title("(а) Длина случайного дебюта")
    axes[0].legend(fontsize=8)
    ax = axes[1]
    xs = np.arange(len(ladder))
    def val(st_new, st_diag, o):  # noqa: E306
        return st_diag["per_opponent"][o] if o == "lookahead" else st_new["per_opponent"][o]
    for name, stn, std_, color, mk in ((ref, nst[ref], S[ref], C_REF, "o"), (sel, nst[sel], S[sel], C_SEL, "o"),
                                         ("эталон тактик", nst_ref["tactical"], S_ref["tactical"], C_T, "s")):
        ax.plot(xs, [val(stn, std_, o) for o in ladder], color=color, marker=mk, label=name, ls="-" if mk == "o" else ":")
    ax.set_xticks(xs, [OPP_NAMES[o].replace(" на ", "\nна ") + ("\n(новый)" if o != "lookahead" else "\n(тест)") for o in ladder], fontsize=8)
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.02)
    ax.set_title("(б) Соперники с перебором на 1–4 хода")
    ax.legend(fontsize=8)
    fig.suptitle("R4. Сдвиг условий игры без переобучения", fontweight="bold")
    plotting.save(fig, fig_dir / "r4_shift.png")


def draw_board(ax, d, Circle, Rectangle, FancyArrow) -> None:
    b: Board = d["_board"]
    grid = b.to_grid()
    me = b.to_move
    ax.add_patch(Rectangle((-0.5, -0.5), COLS, ROWS, color="#2a5aa6", zorder=0))
    opp_cells = completing_cells(b.bb[1 - me], b.mask)
    for r in range(ROWS):
        for c in range(COLS):
            y = ROWS - 1 - r
            v = grid[r, c]
            face = {0: "#fcfcfb", 1: "#e34948", 2: "#eda100"}[int(v)]
            ax.add_patch(Circle((c, y), 0.4, color=face, zorder=1))
            bit = 1 << (c * H + (ROWS - 1 - r))
            if v == 0 and opp_cells & bit:
                ax.text(c, y, "×", ha="center", va="center", fontsize=13, color="#b3261e", zorder=2, fontweight="bold")
    # ход агента: пунктирный круг в клетку, куда упала фишка
    m = d["move"]
    y_m = b.heights[m] - m * H
    ax.add_patch(Circle((m, y_m), 0.43, fill=False, ls="--", lw=2.2, ec="black", zorder=3))
    for c in d["correct"]:
        ax.text(c, ROWS - 0.25, "▲", ha="center", va="center", fontsize=11, color="#1baf7a")
    ax.text(m, ROWS + 0.15, "ход", ha="center", va="center", fontsize=8)
    for c in range(COLS):
        q = d["q"][c]
        txt = "—" if c not in d["legal"] else f"{q:+.2f}".replace(".", ",")
        ax.text(c, -0.85, txt, ha="center", va="center", fontsize=7, fontweight="bold" if c == m else "normal",
                color="black" if c == m else plotting.TEXT2)
    ax.text(-0.5, -1.3, f"агент: {'X' if me == 0 else 'O'}; Q по столбцам", fontsize=7, color=plotting.TEXT2, va="center")
    ax.set_xlim(-0.6, COLS - 0.4)
    ax.set_ylim(-1.5, ROWS + 0.4)
    ax.set_aspect("equal")
    ax.axis("off")
