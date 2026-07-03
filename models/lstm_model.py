"""
LSTM Model — learns price movement patterns from historical data
and predicts the probability of an upward move.
"""

from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from loguru import logger


# ──────────────────────────────────────────────────────────────────────
# Network Architecture
# ──────────────────────────────────────────────────────────────────────

class LSTMNetwork(nn.Module):
    """
    Multi-layer LSTM with dropout for binary classification
    (price goes up or down).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, input_size)
        lstm_out, _ = self.lstm(x)
        # Take the last time step
        last_hidden = lstm_out[:, -1, :]
        out = self.dropout(last_hidden)
        out = self.relu(self.fc1(out))
        out = self.sigmoid(self.fc2(out))
        return out.squeeze(-1)


# ──────────────────────────────────────────────────────────────────────
# Trainer / Predictor
# ──────────────────────────────────────────────────────────────────────

class LSTMModel:
    """
    High-level wrapper for training, saving, loading, and predicting
    with the LSTM network.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.network = LSTMNetwork(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=learning_rate)
        self.criterion = nn.BCELoss()
        self.history: dict = {"train_loss": [], "val_loss": [], "val_acc": []}

        logger.info(
            f"LSTMModel initialized: input={input_size}, "
            f"hidden={hidden_size}, layers={num_layers}, device={self.device}"
        )

    # ────────────────────────────────────────────────────────────────
    # Training
    # ────────────────────────────────────────────────────────────────

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        patience: int = 15,
    ) -> dict:
        """
        Train the model with early stopping.

        Returns the training history dict.
        """
        train_loader = self._make_loader(X_train, y_train, batch_size, shuffle=True)
        val_loader = self._make_loader(X_val, y_val, batch_size, shuffle=False)

        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        logger.info(f"Training started: {epochs} epochs, batch_size={batch_size}")

        for epoch in range(1, epochs + 1):
            # — Train —
            self.network.train()
            train_losses = []
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                self.optimizer.zero_grad()
                predictions = self.network(X_batch)
                loss = self.criterion(predictions, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
                self.optimizer.step()
                train_losses.append(loss.item())

            avg_train_loss = np.mean(train_losses)

            # — Validate —
            val_loss, val_acc = self._evaluate(val_loader)

            self.history["train_loss"].append(avg_train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            # — Early stopping —
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in self.network.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch % 10 == 0 or epoch == 1:
                logger.info(
                    f"Epoch {epoch:3d}/{epochs} | "
                    f"Train Loss: {avg_train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Val Acc: {val_acc:.2%} | "
                    f"{'★' if patience_counter == 0 else ''}"
                )

            if patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Restore best model
        if best_state is not None:
            self.network.load_state_dict(best_state)
            logger.info(f"Restored best model (val_loss={best_val_loss:.4f})")

        return self.history

    # ────────────────────────────────────────────────────────────────
    # Prediction
    # ────────────────────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict probabilities for input windows.

        Returns
        -------
        probabilities : np.ndarray — probability of UP move (0..1)
        predictions : np.ndarray — binary predictions (0 or 1)
        """
        self.network.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            probs = self.network(X_tensor).cpu().numpy()

        preds = (probs >= 0.5).astype(float)
        return probs, preds

    def predict_single(self, window: np.ndarray) -> Tuple[float, int]:
        """
        Predict for a single window.

        Returns (probability, prediction)
        """
        X = window.reshape(1, *window.shape)
        probs, preds = self.predict(X)
        return float(probs[0]), int(preds[0])

    # ────────────────────────────────────────────────────────────────
    # Save / Load
    # ────────────────────────────────────────────────────────────────

    def save(self, path: str):
        """Save model weights."""
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model_state_dict": self.network.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.history,
        }, filepath)
        logger.info(f"Model saved to {filepath}")

    def load(self, path: str):
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.network.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.history = checkpoint.get("history", {})
        logger.info(f"Model loaded from {path}")

    # ────────────────────────────────────────────────────────────────
    # Internal
    # ────────────────────────────────────────────────────────────────

    def _make_loader(
        self, X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool
    ) -> DataLoader:
        dataset = TensorDataset(
            torch.FloatTensor(X),
            torch.FloatTensor(y),
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    def _evaluate(self, loader: DataLoader) -> Tuple[float, float]:
        """Evaluate on a DataLoader, return (loss, accuracy)."""
        self.network.eval()
        losses, correct, total = [], 0, 0

        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                preds = self.network(X_batch)
                loss = self.criterion(preds, y_batch)
                losses.append(loss.item())

                binary_preds = (preds >= 0.5).float()
                correct += (binary_preds == y_batch).sum().item()
                total += len(y_batch)

        avg_loss = np.mean(losses)
        accuracy = correct / total if total > 0 else 0
        return avg_loss, accuracy
