"""Streamlit UI: upload data, train the MAS pipeline, predict one case.

Run:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from agents import OrchestratorAgent, VOICE_FEATURES

st.set_page_config(page_title="Parkinson's Detection — MAS", page_icon="🧠")
st.title("🧠 Parkinson's Disease Detection with MAS")
st.caption("Multi-Agent System: Data → Preprocessing → Model → Prediction → Explainability")

uploaded = st.file_uploader("Upload parkinsons.csv (with 'status' column)", type="csv")

if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = OrchestratorAgent()

orchestrator = st.session_state.orchestrator

if st.button("Run MAS pipeline"):
    if uploaded is not None:
        uploaded.seek(0)
        import io
        import pandas as pd
        df = pd.read_csv(io.BytesIO(uploaded.read()))
        df.to_csv("data/uploaded.csv", index=False)
        report = orchestrator.run_pipeline(data_path="data/uploaded.csv")
    else:
        report = orchestrator.run_pipeline()
    st.success(f"Trained on {report['n_samples']} samples "
               f"({report['positive_cases']} Parkinson's cases)")
    st.json(report["metrics"])
    st.subheader("Top influential features")
    st.dataframe(report["top_features"])

st.divider()
st.subheader("Predict a case")
features = {col: st.number_input(col, value=0.0) for col in VOICE_FEATURES}
if st.button("Predict"):
    try:
        st.json(orchestrator.predict(features))
    except Exception as exc:  # model not trained yet
        st.warning(f"Run the MAS pipeline first. ({exc})")
