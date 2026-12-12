"""Orchestrator agent: coordinates the MAS pipeline end-to-end."""
from __future__ import annotations

from .base import Agent, Message, MessageBus
from .data_agent import TARGET, DataAgent
from .explainability_agent import ExplainabilityAgent
from .model_agent import ModelAgent
from .prediction_agent import PredictionAgent
from .preprocessing_agent import PreprocessingAgent


class OrchestratorAgent(Agent):
    """Pipeline: Data -> Preprocessing -> Model -> Explainability."""

    def __init__(self, bus: MessageBus | None = None):
        super().__init__("orchestrator", bus or MessageBus())
        self.data_agent = self.bus.register(DataAgent())
        self.preprocessing_agent = self.bus.register(PreprocessingAgent())
        self.model_agent = self.bus.register(ModelAgent())
        self.prediction_agent = self.bus.register(PredictionAgent())
        self.explainability_agent = self.bus.register(ExplainabilityAgent())
        # Shared trained artifacts for the prediction/explainability agents.
        self.prediction_agent.preprocessor = self.preprocessing_agent

    def handle(self, message: Message):
        if message.msg_type == "run_pipeline":
            return self.run_pipeline(**(message.payload or {}))
        if message.msg_type == "predict":
            return self.predict(message.payload)
        raise ValueError(f"orchestrator: unknown type '{message.msg_type}'")

    def run_pipeline(self, data_path: str | None = None,
                     n_samples: int = 195, top_k: int = 5) -> dict:
        df = self.send("data_agent", "load",
                       {"path": data_path, "n_samples": n_samples})
        X = self.send("preprocessing_agent", "fit_transform",
                      {"train": df, "target": TARGET})
        metrics = self.send("model_agent", "train", {
            "X": X, "y": df[TARGET].to_numpy(),
            "feature_columns": self.preprocessing_agent.feature_columns,
        })
        self.prediction_agent.model = self.model_agent.model
        top_features = self.send("explainability_agent", "explain",
                                 {"top_k": top_k})
        return {
            "n_samples": int(len(df)),
            "n_features": int(len(self.preprocessing_agent.feature_columns)),
            "positive_cases": int(df[TARGET].sum()),
            "metrics": metrics,
            "top_features": top_features,
        }

    def predict(self, features: dict) -> dict:
        result = self.send("prediction_agent", "predict", features)
        result["top_features"] = self.send(
            "explainability_agent", "explain", {"top_k": 5})
        return result
