"""Проверки ДЗ3: дополнительные обучения отличаются от выбранной модели только заявленными ключами,
шум на входе не меняет дебют и ходы соперника, разбор ходов совпадает со счётчиками оценки,
поиск предотвратимой вилки и хранение партий работают корректно."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from connectx_rl.board import Board
from connectx_rl.evaluate import run_matches
from connectx_rl.hw3 import Layout, all_jobs, game_rows, read_games, write_games
from connectx_rl.hw3_report import analyze_records, classify, fork_preventing_moves, line_dirs, rate_ci
from connectx_rl.model import DQNAgent, NoisyDQNAgent, QNet
from connectx_rl.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/hw3/experiments.yaml"
CKPT = ROOT / "runs/threats_shaped_mlp/seed0/best.pt"


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


@pytest.fixture(scope="module")
def lay():
    import os

    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        yield Layout(REGISTRY)
    finally:
        os.chdir(cwd)


def test_extra_trainings_differ_only_by_registered_keys(lay):
    base = flatten(lay.base)
    reg = lay.reg["robustness"]
    expected = {reg["extra_seeds"]["arm"]: {}} | {b["arm"]: b["overrides"] for b in reg["budget"]}
    for arm, cfg in lay.train_cfgs.items():
        diff = {k: v for k, v in flatten(cfg).items() if base.get(k) != v}
        diff.pop("experiment")
        diff.pop("seeds", None)
        assert diff == expected[arm], arm
        assert cfg["eval"]["val"] == lay.base["eval"]["val"]  # та же валидация для выбора чекпойнта
        assert load_config(ROOT / lay.cfg_path(arm)) == cfg
    assert lay.train_cfgs[reg["extra_seeds"]["arm"]]["seeds"] == [5, 6, 7, 8, 9]


def test_diagnostic_set_is_fresh_and_follows_test_protocol(lay):
    diag, base = lay.diag, lay.base
    used = {base["eval"]["val"]["seed"], 2000, 3000, 4000}
    assert diag["seed"] not in used
    assert diag["opponents"] == base["eval"]["test"]["opponents"]
    assert diag["games_per_opponent"] == base["eval"]["test"]["games_per_opponent"]
    assert diag["opening_plies"] == base["eval"]["test"]["opening_plies"]
    jobs = all_jobs(lay)
    assert len({(j.check, j.key) for j in jobs}) == len(jobs)


def test_noise_free_agent_equals_plain_agent_and_noise_keeps_pairing():
    spec = f"dqn:{CKPT}"
    clean = run_matches(spec, ["random", "tactical"], 10, 777, 2)
    zero = run_matches(f"noisydqn:0:0,1,2,3:{CKPT}", ["random", "tactical"], 10, 777, 2)
    noisy = run_matches(f"noisydqn:0.5:0,1,2,3:{CKPT}", ["random", "tactical"], 10, 777, 2)
    assert [r["moves"] for r in clean] == [r["moves"] for r in zero]
    assert [r["moves"][:r["opening"]] for r in clean] == [r["moves"][:r["opening"]] for r in noisy]
    assert [r["agent_first"] for r in clean] == [r["agent_first"] for r in noisy]
    with pytest.raises(ValueError):
        NoisyDQNAgent(QNet(), 0.1, [3])  # у baseline только каналы 0 и 1


def test_replay_classification_matches_evaluation_counters():
    agent = DQNAgent.from_checkpoint(CKPT)
    recs = run_matches(f"dqn:{CKPT}", ["random", "tactical", "lookahead"], 20, 999, 2)
    decisions, games = analyze_records(recs, agent, dict(arm="x", seed=0))  # внутри сверка со счётчиками
    assert len(games) == len(recs)
    assert all(g["cause"] for g in games if g["result"] == 0.0)
    for d in decisions:
        if d["error"]:
            assert d["gap"] is None or d["gap"] <= 0
        elif d["situation"] in ("win", "block", "trap") and d["gap"] is not None:
            assert d["gap"] >= 0


def test_classify_and_line_direction():
    agent = DQNAgent(QNet(features="threats"))
    b = Board.from_moves([3, 0, 2, 5, 1])  # у X угроза в столбце 4 по горизонтали, ходит O
    d = classify(b, 6, agent)
    assert (d["situation"], d["action"], d["error"], d["dirs"], d["crit_col"]) == ("block", "unsafe", "missed_block", "горизонталь", 4)
    assert classify(b, 4, agent)["error"] is None
    b = Board.from_moves([0, 1, 0, 1, 0])  # у X три в столбце 0
    assert line_dirs(b.bb[0], 1 << b.heights[0]) == "вертикаль"


def test_fork_preventing_moves():
    # X: 3 и 2 внизу, O: 3 сверху. Ходит O. Если O сыграет 6, X ставит 4 и получает _XXX_ (вилка).
    b = Board.from_moves([3, 3, 2])
    assert fork_preventing_moves(b, 6) == [1, 4]
    assert fork_preventing_moves(b, 1) == []  # ход 1 сам предотвращает вилку


def test_games_roundtrip_and_deterministic_gzip(tmp_path):
    recs = run_matches("random", ["tactical"], 4, 1, 2)
    rows = game_rows(recs, "diag", "c", "ref_random", 0)
    p1, p2 = tmp_path / "a.csv.gz", tmp_path / "b.csv.gz"
    write_games(p1, rows)
    write_games(p2, rows)
    assert p1.read_bytes() == p2.read_bytes()
    back = read_games(p1)
    for a, b in zip(rows, back):
        assert a == b


def test_rate_ci_resamples_games():
    rate, ci, n, e = rate_ci({i: (i % 2, 1) for i in range(200)})
    assert (n, e) == (200, 100) and rate == 0.5 and ci[0] < 0.5 < ci[1]
    assert rate_ci({}) == (None, None, 0, 0)
    assert np.isclose(rate_ci({0: (1, 4), 1: (1, 4)})[0], 0.25)
