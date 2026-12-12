"""Agent 1: loads and validates the Parkinson's voice-measurement dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from .base import Agent, Message

TARGET = "status"

# Feature names of the UCI Parkinsons dataset (voice measures).
VOICE_FEATURES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)", "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA",
    "spread1", "spread2", "D2", "PPE",
]


class DataAgent(Agent):
    def __init__(self, bus=None):
        super().__init__("data_agent", bus)

    def handle(self, message: Message):
        if message.msg_type == "load":
            path = message.payload.get("path") if message.payload else None
            if path:
                return self.load_csv(path)
            return self.generate_synthetic(
                n_samples=message.payload.get("n_samples", 195)
                if message.payload else 195
            )
        raise ValueError(f"data_agent: unknown message type '{message.msg_type}'")

    @staticmethod
    def load_csv(path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        if TARGET not in df.columns:
            raise ValueError(f"Dataset must contain a '{TARGET}' column (0/1)")
        df = df.dropna(subset=[TARGET]).copy()
        df[TARGET] = df[TARGET].astype(int)
        return df

    @staticmethod
    def generate_synthetic(n_samples: int = 195, seed: int = 42) -> pd.DataFrame:
        """Parity-shaped demo data (real voice features, synthetic values).

        Used only when no real CSV is supplied so the pipeline runs offline.
        """
        X, y = make_classification(
            n_samples=n_samples, n_features=len(VOICE_FEATURES),
            n_informative=12, n_redundant=4, weights=[0.25, 0.75],
            class_sep=1.2, random_state=seed,
        )
        df = pd.DataFrame(X, columns=VOICE_FEATURES)
        # Shift a few features to plausible positive measurement scales.
        for col in VOICE_FEATURES[:5]:
            df[col] = df[col].abs() + 1.0
        df[TARGET] = y
        return df
