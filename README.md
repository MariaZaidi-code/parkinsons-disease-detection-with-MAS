# Parkinson's Disease Detection with MAS

A **Multi-Agent System (MAS)** that detects Parkinson's disease from voice
measurements. Specialized agents communicate over a lightweight message bus,
each owning one stage of the ML pipeline — so any agent can be replaced,
extended, or reused independently.

> ⚠️ Research/demo tool only. Not a medical device and not a substitute for
> clinical diagnosis.

## Architecture

```
                ┌──────────────────────────────┐
                │      Orchestrator Agent      │  coordinates the pipeline
                └──────────────┬───────────────┘
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
 ┌─────────────┐      ┌────────────────┐      ┌──────────────┐
 │ Data Agent  │ ───► │ Preprocessing  │ ───► │ Model Agent  │
 │ load/valid. │      │ impute + scale │      │ RF / LR / SVM│
 └─────────────┘      └────────────────┘      └──────┬───────┘
                                                     │
                              ┌──────────────────────┴───────────────────┐
                              ▼                                          ▼
                     ┌──────────────────┐                      ┌──────────────────┐
                     │ Prediction Agent │                      │ Explainability   │
                     │ single-case risk │                      │ top features     │
                     └──────────────────┘                      └──────────────────┘

        All agents communicate via MessageBus (agents/base.py)
```

| Agent | File | Responsibility |
|---|---|---|
| **DataAgent** | `agents/data_agent.py` | Loads/validates CSV (`status` target), or generates synthetic demo data |
| **PreprocessingAgent** | `agents/preprocessing_agent.py` | Median imputation + `StandardScaler` |
| **ModelAgent** | `agents/model_agent.py` | Trains Random Forest / Logistic Regression / SVM, selects best by F1, refits on all data |
| **PredictionAgent** | `agents/prediction_agent.py` | Predicts one case → label + probability |
| **ExplainabilityAgent** | `agents/explainability_agent.py` | Ranks top features by importance / coefficient magnitude |
| **OrchestratorAgent** | `agents/orchestrator.py` | Wires agents together, runs the pipeline via messages |

## Quickstart

```bash
git clone https://github.com/MariaZaidi-code/parkinsons-disease-detection-with-MAS.git
cd parkinsons-disease-detection-with-MAS
pip install -r requirements.txt

python main.py                                   # synthetic demo data
python main.py --data data/parkinsons.csv        # real dataset
streamlit run app.py                             # web UI
python -m pytest tests/ -q                       # tests
```

### Predict a single case

```bash
python main.py --predict '{"MDVP:Fo(Hz)": 119.9, "MDVP:Fhi(Hz)": 157.3, ...all 22 features...}'
```

Output includes `prediction`, `label` (`Parkinson's` / `Healthy`),
`probability_parkinsons`, and the top-5 influential features.

## Dataset

Uses the UCI *Parkinsons* dataset — 22 voice measurements (jitter, shimmer,
harmonics, etc.) with a binary `status` target (1 = Parkinson's). Place the
CSV at `data/parkinsons.csv` (see `data/README.md`). Without a CSV,
`main.py` falls back to synthetic data with the same feature names so the
pipeline runs offline.

## Project structure

```
parkinsons-disease-detection-with-MAS/
├── agents/            # the MAS: base bus + 6 agents
├── data/              # drop parkinsons.csv here
├── tests/             # pytest smoke tests
├── main.py            # CLI entry point
├── app.py             # Streamlit UI
└── requirements.txt
```

## Tech stack

Python · scikit-learn · pandas · NumPy · Streamlit · pytest
