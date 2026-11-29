"""Q-сеть (MLP) и агент на её основе.

Инференс агента сделан на чистом numpy (те же формулы, что в submission/main.py),
поэтому локальная оценка проверяет ровно то поведение, которое уйдёт на Kaggle.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .agents import Agent
from .board import COLS, FEATURES, ROWS, Board


class QNet(nn.Module):
    """(C,6,7) -> Q(s, a) для 7 столбцов; C = 2 (features="plain") или 4 (features="threats").

    conv: свёрточные слои 3x3 (padding=1, ReLU) -> flatten; затем полносвязные `hidden` -> 7.
    conv=[] даёт обычный MLP.
    """

    def __init__(self, hidden=(256, 256), conv=(), features: str = "plain") -> None:
        super().__init__()
        if features not in FEATURES:
            raise ValueError(f"unknown features: {features!r}")
        layers: list[nn.Module] = []
        ch = 4 if features == "threats" else 2
        for k in conv:
            layers += [nn.Conv2d(ch, k, 3, padding=1), nn.ReLU()]
            ch = k
        layers.append(nn.Flatten())
        d = ch * ROWS * COLS
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, COLS))
        self.net = nn.Sequential(*layers)
        self.hidden, self.conv, self.features = list(hidden), list(conv), features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def numpy_weights(net: QNet) -> list[tuple[str, np.ndarray, np.ndarray]]:
    out = []
    for m in net.net:
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            kind = "conv" if isinstance(m, nn.Conv2d) else "linear"
            out.append((kind, m.weight.detach().cpu().numpy().astype(np.float32),
                        m.bias.detach().cpu().numpy().astype(np.float32)))
    return out


def numpy_forward(weights, x: np.ndarray) -> np.ndarray:
    """Тот же forward на numpy (используется и в submission/main.py)."""
    h = x.astype(np.float32)
    for i, (kind, w, b) in enumerate(weights):
        if kind == "conv":
            hp = np.pad(h, ((0, 0), (1, 1), (1, 1)))
            win = np.lib.stride_tricks.sliding_window_view(hp, (3, 3), axis=(1, 2))  # (C,6,7,3,3)
            h = np.einsum("chwij,ocij->ohw", win, w, optimize=True) + b[:, None, None]
        else:
            h = w @ h.reshape(-1) + b
        if i < len(weights) - 1:
            h = np.maximum(h, 0.0)
    return h


class DQNAgent(Agent):
    """Жадная политика argmax_a Q(s, a) по ЛЕГАЛЬНЫМ ходам (action masking)."""

    name = "dqn"

    def __init__(self, net: QNet, name: str = "dqn") -> None:
        self.weights = numpy_weights(net)
        self.features = getattr(net, "features", "plain")
        self.name = name

    def q_values(self, board: Board) -> np.ndarray:
        return numpy_forward(self.weights, board.planes(self.features))

    def act(self, board: Board, rng: np.random.Generator) -> int:
        q = self.q_values(board)
        q[~board.legal_mask()] = -np.inf
        return int(np.argmax(q))

    @classmethod
    def from_checkpoint(cls, path: str | Path) -> "DQNAgent":
        net = load_qnet(path)
        return cls(net, name=f"dqn[{Path(path).parent.name}/{Path(path).stem}]")


class NoisyDQNAgent(DQNAgent):
    """ДЗ3, проверка устойчивости: гауссовский шум N(0, sigma²) на входных плоскостях `channels`.

    Шум берётся из генератора агента (третий независимый поток партии), поэтому дебют и
    ходы соперника остаются теми же, что без шума, и сравнение по уровням шума парное.
    """

    def __init__(self, net: QNet, sigma: float, channels: list[int], name: str = "noisy_dqn") -> None:
        super().__init__(net, name)
        n_ch = 4 if self.features == "threats" else 2
        if sigma < 0 or not channels or any(not 0 <= c < n_ch for c in channels):
            raise ValueError(f"noise: sigma >= 0, каналы из 0..{n_ch - 1}")
        self.sigma, self.channels = float(sigma), sorted(set(channels))

    def act(self, board: Board, rng: np.random.Generator) -> int:
        x = board.planes(self.features)
        if self.sigma > 0:
            x[self.channels] += rng.normal(0.0, self.sigma, size=(len(self.channels), ROWS, COLS)).astype(np.float32)
        q = numpy_forward(self.weights, x)
        q[~board.legal_mask()] = -np.inf
        return int(np.argmax(q))

    @classmethod
    def from_spec(cls, spec: str) -> "NoisyDQNAgent":
        """'noisydqn:<sigma>:<каналы через запятую>:<путь к чекпойнту>'."""
        sigma, channels, path = spec[len("noisydqn:"):].split(":", 2)
        return cls(load_qnet(path), float(sigma), [int(c) for c in channels.split(",")],
                   name=f"noisy_dqn[{Path(path).parent.name}, sigma={sigma}, ch={channels}]")


def save_checkpoint(path: str | Path, net: QNet, **meta) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "hidden": net.hidden, "conv": net.conv,
                "features": net.features, **meta}, path)


def load_qnet(path: str | Path) -> QNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = QNet(ckpt["hidden"], ckpt.get("conv", []), ckpt.get("features", "plain"))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net
