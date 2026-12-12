import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents import VOICE_FEATURES, OrchestratorAgent


def trained_orchestrator():
    orch = OrchestratorAgent()
    report = orch.run_pipeline()
    return orch, report


def test_pipeline_trains_and_reports_metrics():
    _, report = trained_orchestrator()
    assert report["n_features"] == len(VOICE_FEATURES)
    assert report["n_samples"] > 0
    assert report["metrics"]["selected_model"] in (
        "random_forest", "logistic_regression", "svm")
    for scores in report["metrics"]["candidates"].values():
        assert 0.0 <= scores["accuracy"] <= 1.0
        assert 0.0 <= scores["f1"] <= 1.0
    assert report["metrics"]["candidates"][
        report["metrics"]["selected_model"]]["accuracy"] >= 0.7
    assert len(report["top_features"]) == 5


def test_prediction_shape():
    orch, _ = trained_orchestrator()
    features = {col: 1.0 for col in VOICE_FEATURES}
    result = orch.predict(features)
    assert result["prediction"] in (0, 1)
    assert result["label"] in ("Parkinson's", "Healthy")
    assert 0.0 <= result["probability_parkinsons"] <= 1.0


def test_missing_feature_rejected():
    orch, _ = trained_orchestrator()
    try:
        orch.predict({"MDVP:Fo(Hz)": 120.0})
    except ValueError as exc:
        assert "Missing features" in str(exc)
    else:
        raise AssertionError("expected ValueError for missing features")
