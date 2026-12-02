"""Policy export / numpy inference (identical maths to FPVCore.Policy in static/fpvcore.js)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dynamics import SPEC


class NumpyPolicy:
    """Deterministic tanh-MLP policy: action = clip(MLP(obs), -1, 1)."""

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], meta: dict | None = None) -> None:
        self.layers = [(np.asarray(W, float), np.asarray(b, float)) for W, b in layers]
        self.meta = meta or {}

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, float)
        for i, (W, b) in enumerate(self.layers):
            x = x @ W.T + b
            if i < len(self.layers) - 1:
                x = np.tanh(x)
        return np.clip(x, -1.0, 1.0)

    # ------------------------------------------------------------------ io
    def to_json(self) -> dict:
        return {"type": "mlp-tanh", "obs_dim": SPEC["obs_dim"], "act_dim": SPEC["act_dim"],
                "spec_version": SPEC["version"], "meta": self.meta,
                "layers": [{"W": np.round(W, 7).tolist(), "b": np.round(b, 7).tolist()} for W, b in self.layers]}

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "NumpyPolicy":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("spec_version") != SPEC["version"] or d["obs_dim"] != SPEC["obs_dim"]:
            raise ValueError("Policy was trained for a different simulator spec.")
        return cls([(np.array(l["W"]), np.array(l["b"])) for l in d["layers"]], d.get("meta"))


def from_torch(actor) -> NumpyPolicy:
    import torch.nn as nn
    layers = [(m.weight.detach().double().numpy(), m.bias.detach().double().numpy())
              for m in actor if isinstance(m, nn.Linear)]
    return NumpyPolicy(layers)
