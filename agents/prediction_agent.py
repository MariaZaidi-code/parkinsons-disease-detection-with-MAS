"""Agent 4: single-case prediction via the trained model."""
from __future__ import annotations

from .base import Agent, Message


class PredictionAgent(Agent):
    def __init__(self, bus=None):
        super().__init__("prediction_agent", bus)
        self.model = None          # set by the orchestrator after training
        self.preprocessor = None   # set by the orchestrator after fitting

    def handle(self, message: Message):
        if message.msg_type == "predict":
            return self.predict(message.payload)
        raise ValueError(f"prediction_agent: unknown type '{message.msg_type}'")

    def predict(self, features: dict) -> dict:
        if self.model is None or self.preprocessor is None:
            raise RuntimeError("prediction_agent used before model training")
        cols = self.preprocessor.feature_columns
        missing = [c for c in cols if c not in features]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        X = self.preprocessor.transform([features[c] for c in cols])
        proba = float(self.model.predict_proba(X)[0][1])
        label = int(proba >= 0.5)
        return {
            "prediction": label,
            "label": "Parkinson's" if label else "Healthy",
            "probability_parkinsons": round(proba, 4),
        }
