"""Agent 2: imputes missing values and scales features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .base import Agent, Message


class PreprocessingAgent(Agent):
    def __init__(self, bus=None):
        super().__init__("preprocessing_agent", bus)
        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.feature_columns: list[str] = []

    def handle(self, message: Message):
        if message.msg_type == "fit_transform":
            return self.fit_transform(message.payload["train"], message.payload["target"])
        if message.msg_type == "transform":
            return self.transform(message.payload)
        raise ValueError(f"preprocessing_agent: unknown type '{message.msg_type}'")

    def fit_transform(self, df: pd.DataFrame, target: str):
        self.feature_columns = [c for c in df.columns if c != target]
        X = self.imputer.fit_transform(df[self.feature_columns])
        return self.scaler.fit_transform(X)

    def transform(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float).reshape(1, -1) \
            if np.ndim(X) == 1 else np.asarray(X, dtype=float)
        frame = pd.DataFrame(X, columns=self.feature_columns)
        return self.scaler.transform(self.imputer.transform(frame))
