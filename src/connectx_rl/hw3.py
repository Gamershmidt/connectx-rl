"""ДЗ3: анализ ошибок, срезы, проверки устойчивости выбранного решения (threats_shaped_mlp из ДЗ2).

Реестр: configs/hw3/experiments.yaml. Стадии: configs -> train -> evaluate -> report.
Каждая стадия идемпотентна: готовые обучения и оценки не пересчитываются.

* configs  — полные конфиги дополнительных обучений (сиды 5–9, сокращённый бюджет) из конфига
             выбранной модели плюс override'ы реестра; больше ничего не меняется.
* train    — обучение недостающих запусков (R1: сиды 5–9; R3: 50% и 20% партий).
* evaluate — все партии ДЗ3: диагностический набор (seed 5000), другие наборы партий (R1),
             шум на входе (R2), сокращённый бюджет (R3), сдвиг дебюта и новые соперники (R4).
             Партии хранятся построчно в results/hw3/games/<проверка>.csv.gz (с ходами).
* report   — разбор ошибок, срезы, таблицы и графики (модуль hw3_report).

Выбор модели и чекпойнтов не меняется: оцениваются те же best.pt, что в ДЗ2 (выбраны по
валидации seed 1000). Ни одна настройка не выбирается по результатам ДЗ3.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import io
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .evaluate import run_matches
from .hw2 import apply_dotted, run_bounded, seed_state, smoke_adjust
from .pipeline import validate_training
from .report import checked_evaluation
from .utils import load_config

GAME_COLS = ["check", "condition", "arm", "seed", "opponent", "game_id", "agent_first", "result", "length", "opening",
             "illegal", "win_opps", "missed_wins", "block_opps", "missed_blocks", "safe_opps", "blunders", "moves"]
INT_COLS = ("seed", "game_id", "length", "opening", "win_opps", "missed_wins", "block_opps", "missed_blocks",
            "safe_opps", "blunders")
REFERENCES = ("random", "tactical", "lookahead")
HW2_TEST_SEED = 4000


# ------------------------------------------------------------------------------ storage
def read_games(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in INT_COLS:
            r[k] = int(r[k])
        r["result"] = float(r["result"])
        r["agent_first"] = r["agent_first"] == "True"
        r["illegal"] = r["illegal"] or None
        r["moves"] = [int(m) for m in r["moves"].split()]
    return rows


def write_games(path: Path, rows: list[dict]) -> None:
    """gzip без отметки времени: одинаковые партии дают побайтово одинаковый файл."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=GAME_COLS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({**{k: r[k] for k in GAME_COLS if k != "moves"}, "illegal": r["illegal"] or "",
                    "moves": " ".join(map(str, r["moves"]))})
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        gz.write(buf.getvalue().encode())
    tmp.replace(path)


def game_rows(records: list[dict], check: str, condition: str, arm: str, seed: int) -> list[dict]:
    return [dict(check=check, condition=condition, arm=arm, seed=seed, **{k: r[k] for k in GAME_COLS[4:]}) for r in records]


# ------------------------------------------------------------------------------ layout
@dataclass(frozen=True)
class Job:
    check: str
    condition: str
    arm: str
    seed: int
    spec: str
    split: dict

    @property
    def key(self) -> tuple:
        return (self.condition, self.arm, self.seed)


def shrink_for_smoke(reg: dict) -> dict:
    """Уменьшенный реестр: те же стадии и код, в десятки раз меньше партий и обучений."""
    reg = copy.deepcopy(reg)
    reg["selected"]["seeds"] = reg["selected"]["seeds"][:2]
    reg["reference"]["seeds"] = reg["reference"]["seeds"][:2]
    reg["diagnostic"]["games_per_opponent"] = 20
    r = reg["robustness"]
    r["extra_seeds"]["seeds"] = r["extra_seeds"]["seeds"][:1]
    r["eval_sets"] = [reg["diagnostic"]["seed"], 6000]
    r["noise"]["sigmas"] = [0.0, 0.3]
    r["budget"] = r["budget"][:2]
    r["budget_seeds"] = r["budget_seeds"][:1]
    r["openings"] = [0, reg["diagnostic"]["opening_plies"]]
    r["new_opponents"] = r["new_opponents"][:1]
    return reg


class Layout:
    def __init__(self, registry_path: Path, smoke: bool = False):
        self.registry_path = Path(registry_path)
        reg = load_config(self.registry_path)
        self.reg = shrink_for_smoke(reg) if smoke else reg
        self.smoke = smoke
        self.base = load_config(self.reg["base_config"])
        tag = "smoke_hw3_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") if smoke else None
        self.run_root = Path("runs") / tag if smoke else Path("runs")
        self.res_root = Path("results") / tag if smoke else Path("results") / self.reg["name"]
        self.cfg_dir = self.run_root / "configs" if smoke else self.registry_path.parent
        self.train_cfgs = self._train_configs()

    # ---- arms
    @property
    def selected(self) -> str:
        return self.reg["selected"]["arm"]

    @property
    def reference(self) -> str:
        return self.reg["reference"]["arm"]

    def run_dir(self, arm: str) -> Path:
        if arm == self.selected:
            return Path(self.reg["selected"]["runs"])
        if arm == self.reference:
            return Path(self.reg["reference"]["runs"])
        return self.run_root / arm

    def seeds(self, arm: str) -> list[int]:
        if arm == self.selected:
            return list(self.reg["selected"]["seeds"])
        if arm == self.reference:
            return list(self.reg["reference"]["seeds"])
        return list(self.train_cfgs[arm]["seeds"])

    def ckpt(self, arm: str, seed: int) -> Path:
        return self.run_dir(arm) / f"seed{seed}" / "best.pt"

    def _train_configs(self) -> dict[str, dict]:
        """Дополнительные обучения: конфиг выбранной модели + override'ы реестра, ничего больше."""
        r = self.reg["robustness"]
        out = {}
        extra = copy.deepcopy(self.base)
        extra["experiment"] = r["extra_seeds"]["arm"]
        extra["seeds"] = list(r["extra_seeds"]["seeds"])
        out[extra["experiment"]] = extra
        for b in r["budget"]:
            cfg = copy.deepcopy(self.base)
            cfg["experiment"] = b["arm"]
            cfg["seeds"] = list(r["budget_seeds"])
            apply_dotted(cfg, b["overrides"])
            out[b["arm"]] = cfg
        if self.smoke:
            for arm, cfg in out.items():
                seeds = cfg["seeds"]
                full_eps, full_decay = self.base["train"]["episodes"], self.base["train"]["eps_decay_episodes"]
                frac = cfg["train"]["episodes"] / full_eps
                scaled = cfg["train"]["eps_decay_episodes"] != full_decay
                smoke_adjust(cfg)
                cfg["seeds"] = seeds[:1]
                cfg["train"]["episodes"] = max(500, int(round(1000 * frac / 500)) * 500)
                if scaled:
                    cfg["train"]["eps_decay_episodes"] = max(1, int(600 * frac))
        return out

    def cfg_path(self, arm: str) -> Path:
        return self.cfg_dir / f"{arm}.yaml"

    # ---- splits
    @property
    def diag(self) -> dict:
        return copy.deepcopy(self.reg["diagnostic"])

    def hw2_test_split(self) -> dict:
        d = self.diag
        d.update(seed=HW2_TEST_SEED, games_per_opponent=400)
        return d

    def games_path(self, check: str) -> Path:
        return self.res_root / "games" / f"{check}.csv.gz"


# ------------------------------------------------------------------------------ configs / train
def write_configs(lay: Layout) -> None:
    lay.cfg_dir.mkdir(parents=True, exist_ok=True)
    notes = {lay.reg["robustness"]["extra_seeds"]["arm"]: "R1: те же настройки, новые сиды обучения"}
    for b in lay.reg["robustness"]["budget"]:
        notes[b["arm"]] = (f"R3: {int(100 * b['fraction'])}% партий обучения, расписание ε "
                           + ("масштабировано вместе с бюджетом" if b["schedule"] == "scaled" else "как у полной модели"))
    for arm, cfg in lay.train_cfgs.items():
        header = (f"# Сгенерировано: python -m connectx_rl.hw3 --stage configs (из {lay.registry_path}).\n"
                  f"# {notes[arm]}.\n# База: {lay.reg['base_config']} (выбранная модель ДЗ2), меняются только ключи из реестра.\n")
        lay.cfg_path(arm).write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    print(f"configs: {len(lay.train_cfgs)} файлов в {lay.cfg_dir}")


def check_configs(lay: Layout) -> None:
    for arm, cfg in lay.train_cfgs.items():
        p = lay.cfg_path(arm)
        if not p.is_file() or load_config(p) != cfg:
            raise ValueError(f"{p} отсутствует или не совпадает с реестром: запустите --stage configs")


def train_stage(lay: Layout, jobs: int) -> None:
    check_configs(lay)
    todo = []
    for arm, cfg in lay.train_cfgs.items():
        for seed in cfg["seeds"]:
            if seed_state(cfg, lay.run_dir(arm), seed, reuse=False) == "absent":
                todo.append((arm, seed))
    # длинные обучения первыми
    todo.sort(key=lambda t: (-lay.train_cfgs[t[0]]["train"]["episodes"], t[0], t[1]))
    print(f"train: {len(todo)} запусков обучения, параллельно до {jobs}")
    job_list = []
    for arm, seed in todo:
        d = lay.run_dir(arm)
        d.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "connectx_rl.train", "--config", str(lay.cfg_path(arm)), "--seed", str(seed),
               "--out", str(d / f"seed{seed}")]
        job_list.append((f"{arm}/seed{seed}", cmd, d / f"train_seed{seed}.log"))
    t0 = time.time()
    run_bounded(job_list, jobs)
    print(f"train: готово за {(time.time() - t0) / 60:.1f} мин")
    for arm, cfg in lay.train_cfgs.items():
        validate_training(cfg, lay.run_dir(arm))
    print("train: все чекпойнты проверены")


# ------------------------------------------------------------------------------ evaluate
def noise_condition(group: str, sigma: float) -> str:
    return f"{group}:sigma={sigma:g}"


def all_jobs(lay: Layout) -> list[Job]:
    reg, r = lay.reg, lay.reg["robustness"]
    diag = lay.diag
    sel, ref = lay.selected, lay.reference
    extra = r["extra_seeds"]["arm"]
    dqn = lambda arm, s: f"dqn:{lay.ckpt(arm, s)}"  # noqa: E731
    jobs: list[Job] = []

    def models(check, condition, split, arms=(sel, ref)):
        for arm in arms:
            for s in lay.seeds(arm):
                jobs.append(Job(check, condition, arm, s, dqn(arm, s), split))

    # диагностический набор: выбранная модель, baseline, новые сиды (R1), эталонные игроки
    cond = f"seed={diag['seed']}"
    models("diag", cond, diag, (sel, ref, extra))
    for a in REFERENCES:
        jobs.append(Job("diag", cond, f"ref_{a}", 0, a, diag))
    # R1: другие наборы партий (тест ДЗ2 seed 4000 берётся из ДЗ2, диагностический — из diag)
    for es in r["eval_sets"]:
        if es not in (diag["seed"], HW2_TEST_SEED):
            models("evalsets", f"seed={es}", {**diag, "seed": es})
    # R2: шум на входе
    for sigma in r["noise"]["sigmas"]:
        if sigma <= 0:
            continue
        for group, chs in r["noise"]["channels"].items():
            for s in lay.seeds(sel):
                spec = f"noisydqn:{sigma:g}:{','.join(map(str, chs))}:{lay.ckpt(sel, s)}"
                jobs.append(Job("noise", noise_condition(group, sigma), sel, s, spec, diag))
        for s in lay.seeds(ref):
            spec = f"noisydqn:{sigma:g}:{','.join(map(str, r['noise']['reference_channels']))}:{lay.ckpt(ref, s)}"
            jobs.append(Job("noise", noise_condition("all", sigma), ref, s, spec, diag))
    # R3: сокращённый бюджет обучения
    for b in r["budget"]:
        models("budget", b["arm"], diag, (b["arm"],))
    # R4: длина дебюта и новые соперники
    for k in r["openings"]:
        if k != diag["opening_plies"]:
            models("openings", f"opening={k}", {**diag, "opening_plies": k})
    new = {**diag, "opponents": list(r["new_opponents"])}
    models("new_opponents", "new", new)
    for a in ("tactical", "lookahead"):
        jobs.append(Job("new_opponents", "new", f"ref_{a}", 0, a, new))
    return jobs


def evaluate_stage(lay: Layout, workers: int, checks: list[str] | None = None) -> None:
    jobs = [j for j in all_jobs(lay) if checks is None or j.check in checks]
    for arm in {j.arm for j in jobs if j.spec.startswith(("dqn:", "noisydqn:"))}:
        for s in lay.seeds(arm):
            if not lay.ckpt(arm, s).is_file():
                raise FileNotFoundError(f"нет чекпойнта {lay.ckpt(arm, s)}: сначала --stage train")
    by_check: dict[str, list[Job]] = {}
    for j in jobs:
        by_check.setdefault(j.check, []).append(j)
    t0 = time.time()
    for check, js in by_check.items():
        path = lay.games_path(check)
        rows = read_games(path)
        done = {(r["condition"], r["arm"], r["seed"]) for r in rows}
        todo = [j for j in js if j.key not in done]
        print(f"evaluate {check}: {len(js) - len(todo)} готово, {len(todo)} осталось", flush=True)
        for i, j in enumerate(todo, 1):
            recs = run_matches(j.spec, j.split["opponents"], j.split["games_per_opponent"], j.split["seed"],
                               j.split["opening_plies"], workers=workers)
            rows += game_rows(recs, j.check, j.condition, j.arm, j.seed)
            write_games(path, rows)
            mean = sum(r["result"] for r in recs) / len(recs)
            print(f"  [{check} {i}/{len(todo)}] {j.condition} {j.arm} seed{j.seed}: mean score {mean:.3f} "
                  f"({(time.time() - t0) / 60:.1f} мин)", flush=True)
    print("evaluate: готово")


def load_hw2_test(lay: Layout, arm: str) -> dict[int, list[dict]]:
    """Тест ДЗ2 (seed 4000) выбранной модели и baseline — с проверкой конфига и чекпойнта."""
    split = lay.hw2_test_split()
    key = "selected" if arm == lay.selected else "reference"
    out = {}
    for s in lay.seeds(arm):
        res = checked_evaluation(Path(lay.reg[key]["hw2_test_results"]) / f"test_seed{s}.json", split,
                                 f"dqn:{lay.ckpt(arm, s)}")
        out[s] = res["records"]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", default="configs/hw3/experiments.yaml")
    p.add_argument("--stage", default="all", choices=["all", "configs", "train", "evaluate", "report"])
    p.add_argument("--checks", nargs="*", default=None,
                   help="только эти проверки на стадии evaluate: diag evalsets noise budget openings new_opponents")
    p.add_argument("--smoke", action="store_true", default=os.environ.get("SMOKE") == "1")
    p.add_argument("--jobs", type=int, default=int(os.environ.get("JOBS", os.cpu_count() or 4)))
    p.add_argument("--workers", type=int, default=int(os.environ.get("WORKERS", "8")))
    args = p.parse_args()
    if args.smoke and args.stage != "all":
        p.error("--smoke выполняет все стадии сразу (--stage all)")
    lay = Layout(Path(args.registry), args.smoke)
    stages = ["configs", "train", "evaluate", "report"] if args.stage == "all" else [args.stage]
    for stage in stages:
        print(f"== {stage} ({datetime.now().strftime('%H:%M:%S')})", flush=True)
        if stage == "configs":
            write_configs(lay)
        elif stage == "train":
            train_stage(lay, args.jobs)
        elif stage == "evaluate":
            evaluate_stage(lay, args.workers, args.checks)
        else:
            from .hw3_report import report_stage

            report_stage(lay)


if __name__ == "__main__":
    main()
