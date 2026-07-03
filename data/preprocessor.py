"""
Data Preprocessor — cleans, normalizes, and creates windowed datasets
suitable for LSTM training and inference.
"""

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from loguru import logger


class DataPreprocessor:
    """Transform raw OHLCV + features into ML-ready tensors."""

    def __init__(self):
        self.feature_scaler = MinMaxScaler(feature_range=(0, 1))
        self.price_scaler = MinMaxScaler(feature_range=(0, 1))
        self._is_fitted = False

    # ────────────────────────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        """
        Fit scalers on the data and return a normalized copy.
        Call this on your TRAINING set.
        """
        out = df.copy()

        # Scale features
        out[feature_cols] = self.feature_scaler.fit_transform(df[feature_cols].values)

        # Also fit price scaler on close for inverse_transform later
        self.price_scaler.fit(df[["close"]].values)

        self._is_fitted = True
        logger.info(f"Fitted scalers on {len(df)} rows, {len(feature_cols)} features")
        return out

    def transform(self, df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        """
        Transform data using already-fitted scalers.
        Call this on your VALIDATION / LIVE set.
        """
        if not self._is_fitted:
            raise RuntimeError("Must call fit_transform() first")

        out = df.copy()
        out[feature_cols] = self.feature_scaler.transform(df[feature_cols].values)
        return out

    def inverse_transform_price(self, scaled_prices: np.ndarray) -> np.ndarray:
        """Convert scaled prices back to original scale."""
        return self.price_scaler.inverse_transform(
            scaled_prices.reshape(-1, 1)
        ).flatten()

    @staticmethod
    def create_windows(
        df: pd.DataFrame,
        feature_cols: list[str],
        window_size: int = 60,
        target_col: str = "target",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding-window arrays for LSTM.

        Returns
        -------
        X : np.ndarray of shape (samples, window_size, num_features)
        y : np.ndarray of shape (samples,)
        """
        features = df[feature_cols].values
        targets = df[target_col].values if target_col in df.columns else None

        X, y = [], []
        for i in range(window_size, len(features)):
            X.append(features[i - window_size : i])
            if targets is not None:
                y.append(targets[i])

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32) if targets is not None else np.zeros(len(X))

        logger.info(f"Created {len(X)} windows of size {window_size}")
        return X, y

    @staticmethod
    def create_target(df: pd.DataFrame, lookahead: int = 1) -> pd.DataFrame:
        """
        Create binary target: 1 if close[t+lookahead] > close[t], else 0.
        This is the label the LSTM will learn to predict.
        """
        out = df.copy()
        future_close = out["close"].shift(-lookahead)
        out["target"] = (future_close > out["close"]).astype(float)
        out.dropna(subset=["target"], inplace=True)
        
        up = out["target"].sum()
        down = len(out) - up
        logger.info(
            f"Target created: {int(up)} up ({up/len(out)*100:.1f}%) / "
            f"{int(down)} down ({down/len(out)*100:.1f}%)"
        )
        return out

    @staticmethod
    def train_val_split(
        X: np.ndarray, y: np.ndarray, val_ratio: float = 0.2
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Temporal split (NOT random) to avoid lookahead bias.
        Last val_ratio fraction is used for validation.
        """
        split_idx = int(len(X) * (1 - val_ratio))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        logger.info(f"Train: {len(X_train)} | Val: {len(X_val)}")
        return X_train, X_val, y_train, y_val
