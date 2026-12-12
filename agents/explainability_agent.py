"""Agent 5: ranks the features that drove the model's decisions."""
from __future__ import annotations

import numpy as np

from .base import Agent, Message


class ExplainabilityAgent(Agent):
    def __init__(self, bus=None):
        super().__init__("explainability_agent", bus)

    def handle(self, message: Message):
        if message.msg_type == "explain":
            top_k = message.payload.get("top_k", 5) if message.payload else 5
            return self.top_features(top_k)
        raise ValueError(f"explainability_agent: unknown type '{message.msg_type}'")

    def top_features(self, top_k: int = 5) -> list[dict]:
        # Delegate to the model agent through the bus (agent-to-agent message).
        model_agent = self.bus.agents["model_agent"]
        model, cols = model_agent.model, model_agent.feature_columns
        if model is None:
            raise RuntimeError("explainability_agent used before model training")
        if hasattr(model, "feature_importances_"):
            scores = model.feature_importances_
        else:  # logistic regression / SVM: use |coefficient| magnitude
            coef = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
            scores = np.abs(coef)
        order = np.argsort(scores)[::-1][:top_k]
        return [
            {"feature": cols[i], "importance": round(float(scores[i]), 4)}
            for i in order
        ]
