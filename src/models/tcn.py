"""The main model: a causal temporal convolution network over the recent hours of all inputs.

The network reads the market history. Portfolio state joins after the convolutions, because only its
current value matters. This also lets a backtest encode the market once and then follow its own
position cheaply.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.models.checkpoint import fingerprint, load_checkpoint, save_checkpoint
from src.models.inputs import TrainingSet

if "lightgbm" in sys.modules:
    raise ImportError("PyTorch cannot share a process with LightGBM; see src/models/tabular.py")


class Block(nn.Module):
    """Two causal convolutions with a shortcut."""

    def __init__(self, inputs: int, channels: int, kernel: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.padding = (kernel - 1) * dilation
        self.first = nn.Conv1d(inputs, channels, kernel, dilation=dilation)
        self.second = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.shortcut = nn.Conv1d(inputs, channels, 1) if inputs != channels else nn.Identity()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x
        for convolution in (self.first, self.second):
            y = self.dropout(torch.relu(convolution(nn.functional.pad(y, (self.padding, 0)))))
        return y + self.shortcut(x)


class Network(nn.Module):
    def __init__(self, inputs: int, states: int, p: dict[str, Any]) -> None:
        super().__init__()
        c = p["channels"]
        self.blocks = nn.Sequential(
            *(
                Block(inputs if i == 0 else c, c, p["kernel_size"], 2**i, p["dropout"])
                for i in range(p["conv_layers"])
            )
        )
        self.hidden = nn.Linear(c + states, c)
        self.output = nn.Linear(c, 1)

    def encode(self, sequences: torch.Tensor) -> torch.Tensor:
        return self.blocks(sequences.transpose(1, 2))[:, :, -1]

    def forward(self, sequences: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        joined = torch.cat([self.encode(sequences), state], dim=1)
        return self.output(torch.relu(self.hidden(joined))).squeeze(1)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class TCNModel:
    def __init__(self, parameters: dict[str, Any], training: dict[str, Any], seed: int) -> None:
        self.p, self.t, self.seed = parameters, training, seed
        self.device = pick_device(training["device"])
        self.network: Network | None = None
        self.target_scale = 1.0
        self.history: list[dict[str, float]] = []
        self.best_epoch = 0
        self._head: tuple[np.ndarray, ...] = ()

    def _windows(self, inputs: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """Hours before the start of the data are neutral. `inputs` begins with that padding."""
        length = self.p["sequence_length"]
        return inputs[rows[:, None] + torch.arange(length, device=inputs.device)]

    def _padded(self, inputs: np.ndarray) -> torch.Tensor:
        padding = np.zeros((self.p["sequence_length"] - 1, inputs.shape[1]), dtype=np.float32)
        return torch.from_numpy(np.vstack([padding, inputs])).to(self.device)

    def fit(
        self, data: TrainingSet, checkpoint: Path | None = None, on_epoch: Callable[[int], None] | None = None
    ) -> TCNModel:
        """Train with early stopping on the last part of the training window.

        All randomness of an epoch comes from (seed, epoch). A run resumed from a checkpoint
        therefore continues exactly as if it had never stopped.
        """
        split = int(len(data.rows) * (1 - self.t["early_stopping_fraction"]))
        check_rows = data.rows[split:]
        fit_rows = data.rows[data.rows < check_rows[0] - data.label_span]
        self.target_scale = float(np.std(data.target[fit_rows])) or 1.0
        identity = fingerprint(
            self.p, self.t, self.seed, len(data.rows), int(data.rows[0]), int(data.rows[-1]),
            float(data.inputs[data.rows].sum(dtype=float)), float(data.target[data.rows].sum()),
        )  # fmt: skip

        torch.manual_seed(self.seed)
        self.network = Network(data.inputs.shape[1], data.states.shape[-1], self.p).to(self.device)
        optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=self.p["learning_rate"], weight_decay=self.p["weight_decay"]
        )
        loss_function = nn.HuberLoss()
        inputs = self._padded(data.inputs)
        target = torch.from_numpy((data.target / self.target_scale).astype(np.float32)).to(self.device)
        check_state = data.one_state_per_row(check_rows, np.random.default_rng(self.seed))

        progress = {"epoch": 0, "best_loss": float("inf"), "best_epoch": 0, "history": []}
        best = _copy(self.network)
        if checkpoint and (saved := load_checkpoint(checkpoint, identity)):
            progress, best = saved["progress"], saved["best"]
            self.network.load_state_dict(saved["network"])
            optimizer.load_state_dict(saved["optimizer"])

        while (
            progress["epoch"] < self.t["max_epochs"]
            and progress["epoch"] - progress["best_epoch"] < self.t["early_stopping_patience"]
        ):
            epoch = progress["epoch"] + 1
            rng = np.random.default_rng([self.seed, epoch])
            torch.manual_seed(self.seed * 1000 + epoch)
            order = rng.permutation(fit_rows)
            states = torch.from_numpy(data.one_state_per_row(order, rng)).to(self.device)
            positions = torch.from_numpy(order).to(self.device)
            self.network.train()
            total = torch.zeros((), device=self.device)
            for start in range(0, len(order), self.p["batch_size"]):
                rows = positions[start : start + self.p["batch_size"]]
                forecast = self.network(self._windows(inputs, rows), states[start : start + len(rows)])
                loss = loss_function(forecast, target[rows])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.t["gradient_clip"])
                optimizer.step()
                total += loss.detach() * len(rows)
            forecast = self._forward(inputs, check_rows, check_state)
            check_loss = float(loss_function(forecast, target[torch.from_numpy(check_rows).to(self.device)]))
            train_loss = float(total) / len(order)
            if not np.isfinite([check_loss, train_loss]).all():
                raise ArithmeticError(f"Training diverged in epoch {epoch}")
            progress["epoch"] = epoch
            progress["history"].append({"epoch": epoch, "train_loss": train_loss, "check_loss": check_loss})
            if check_loss < progress["best_loss"]:
                progress["best_loss"], progress["best_epoch"], best = check_loss, epoch, _copy(self.network)
            if checkpoint:
                save_checkpoint(
                    checkpoint,
                    {"identity": identity, "progress": progress, "best": best,
                     "network": _copy(self.network), "optimizer": optimizer.state_dict()},
                )  # fmt: skip
            if on_epoch:
                on_epoch(epoch)

        self.network.load_state_dict(best)
        self.history, self.best_epoch = progress["history"], progress["best_epoch"]
        self._prepare_head()
        return self

    @torch.no_grad()
    def _forward(self, inputs: torch.Tensor, rows: np.ndarray, states: np.ndarray) -> torch.Tensor:
        self.network.eval()
        positions, state = torch.from_numpy(rows).to(self.device), torch.from_numpy(states).to(self.device)
        return torch.cat(
            [
                self.network(self._windows(inputs, positions[i : i + 2048]), state[i : i + 2048])
                for i in range(0, len(rows), 2048)
            ]
        )

    def predict(self, inputs: np.ndarray, rows: np.ndarray, states: np.ndarray) -> np.ndarray:
        """Expected relative log return. `states` has one line for each requested row."""
        return self._forward(self._padded(inputs), rows, states).cpu().numpy() * self.target_scale

    @torch.no_grad()
    def encode(self, inputs: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Everything the forecast needs except the portfolio state."""
        self.network.eval()
        padded, positions = self._padded(inputs), torch.from_numpy(rows).to(self.device)
        parts = [self.network.encode(self._windows(padded, positions[i : i + 2048])) for i in range(0, len(rows), 2048)]
        encoded = torch.cat(parts).cpu().numpy()
        weights = self._head[0]
        return encoded @ weights[: encoded.shape[1]] + self._head[1]

    def _prepare_head(self) -> None:
        hidden, output = self.network.hidden, self.network.output
        self._head = tuple(
            a.detach().cpu().numpy() for a in (hidden.weight.T, hidden.bias, output.weight[0], output.bias)
        )

    def forecast(self, encoded: np.ndarray, state: np.ndarray) -> float:
        weights, _, output, bias = self._head
        hidden = np.maximum(encoded + state @ weights[-len(state) :], 0)
        return float((hidden @ output + bias[0]) * self.target_scale)


def _copy(network: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in network.state_dict().items()}
