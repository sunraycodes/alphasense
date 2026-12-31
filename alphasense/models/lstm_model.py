"""Optional PyTorch LSTM sequence forecaster evaluated strictly out-of-sample.

Deep learning is never assumed superior automatically; `LSTMForecaster` only
participates when `torch` is installed and is selected only if it outperforms
linear and tree baselines on purged walk-forward folds.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from alphasense.models.baseline import ReturnForecaster


class LSTMForecaster(ReturnForecaster):
    """Lightweight sequence LSTM regressor using PyTorch when installed."""

    model_name = "lstm_pytorch"

    def __init__(
        self,
        seq_len: int = 10,
        hidden_size: int = 16,
        epochs: int = 20,
        learning_rate: float = 1e-3,
        random_state: int = 42,
    ) -> None:
        self._seq_len = seq_len
        self._hidden_size = hidden_size
        self._epochs = epochs
        self._lr = learning_rate
        self._seed = random_state
        self._net = None
        self._mean_x: Optional[np.ndarray] = None
        self._std_x: Optional[np.ndarray] = None
        self._fallback_mean: float = 0.0

    @classmethod
    def is_available(cls) -> tuple[bool, Optional[str]]:
        try:
            import torch  # noqa: F401

            return True, None
        except ImportError:
            return (
                False,
                "Optional PyTorch (`torch`) dependency not installed; skipped in lightweight mode.",
            )

    def _build_sequences(self, X_scaled: np.ndarray) -> np.ndarray:
        n, f = X_scaled.shape
        seqs = np.zeros((n, self._seq_len, f), dtype=np.float32)
        for i in range(n):
            start = max(0, i - self._seq_len + 1)
            window = X_scaled[start : i + 1]
            seqs[i, -len(window) :, :] = window
        return seqs

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LSTMForecaster":
        import torch
        import torch.nn as nn

        torch.manual_seed(self._seed)
        arr_x = X.to_numpy(dtype=np.float32)
        arr_y = y.to_numpy(dtype=np.float32)
        self._fallback_mean = float(np.mean(arr_y)) if len(arr_y) > 0 else 0.0

        self._mean_x = arr_x.mean(axis=0, keepdims=True)
        self._std_x = np.where(arr_x.std(axis=0, keepdims=True) < 1e-6, 1.0, arr_x.std(axis=0, keepdims=True))
        x_norm = (arr_x - self._mean_x) / self._std_x
        seqs = self._build_sequences(x_norm)

        class _SmallLSTM(nn.Module):
            def __init__(self, in_dim: int, hidden: int) -> None:
                super().__init__()
                self.lstm = nn.LSTM(in_dim, hidden, batch_first=True)
                self.head = nn.Linear(hidden, 1)

            def forward(self, x_in: torch.Tensor) -> torch.Tensor:
                out, _ = self.lstm(x_in)
                return self.head(out[:, -1, :]).squeeze(-1)

        net = _SmallLSTM(arr_x.shape[1], self._hidden_size)
        opt = torch.optim.Adam(net.parameters(), lr=self._lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        tx = torch.from_numpy(seqs)
        ty = torch.from_numpy(arr_y)
        net.train()
        for _ in range(self._epochs):
            opt.zero_grad()
            pred = net(tx)
            loss = loss_fn(pred, ty)
            loss.backward()
            opt.step()

        self._net = net
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._net is None or self._mean_x is None or self._std_x is None:
            return np.full(len(X), self._fallback_mean, dtype=float)
        import torch

        arr_x = X.to_numpy(dtype=np.float32)
        x_norm = (arr_x - self._mean_x) / self._std_x
        seqs = self._build_sequences(x_norm)
        self._net.eval()
        with torch.no_grad():
            preds = self._net(torch.from_numpy(seqs)).numpy()
        return preds.astype(float)
