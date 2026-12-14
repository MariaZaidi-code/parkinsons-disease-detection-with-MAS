# System Architecture, Reasoning and Memory

## Pipeline overview

A case flows through specialised agents coordinated by the Diagnosis Agent:
the Data Agent loads and scales a record and logs a sensory observation, the
ML Agent runs the trained voice model, the selected reasoning method
(`io`, `zero_shot_cot`, `few_shot`, `few_shot_cot`, `self_consistency`,
`ml_only`, `tot`, `react`, `tot_react`, `react_reflection`) produces a
label with confidence, evidence and a trace, the Critic reviews that
result, and the Reporter writes the reflection report. Agents communicate
through a message bus (`core/message_bus.py`) and shared state
(`core/shared_state.py`); a `CancelToken` can stop any loop when the user
presses stop.

## How the system decides

The system decides by combining three things. First, a learned model
compares the voice features with patterns it learned from past cases and
suggests whether the voice looks more like Parkinson's voices or healthy
voices. Then a reasoning step weighs the actual evidence feature by
feature, considering the Parkinson's possibility, the healthy possibility,
and being unsure, before settling on an answer. Finally, a checker
verifies that the features quoted in the answer really match the case and
that the answer fits the evidence; if anything does not line up, the
answer is revised. The final answer says what the system leans toward and
how sure it feels, described in plain words. It is a screening opinion
from a teaching prototype, never a medical diagnosis.

## Tree-of-Thought: how it decides and when it stops

Tree-of-Thought (ToT) does not search to a maximum depth. It runs exactly
one selection round: the LLM must return precisely three branches —
`PD`, `HEALTHY` and `UNCERTAIN` — each with a list of named feature
evidence and a score for how well it fits. The branch with the
chosen `best` label wins; if the best branch is `UNCERTAIN`, the label is
resolved from the deterministic feature-range evidence summary instead.
The loop then stops immediately with stop reason `final_answer` (logged as
the final step, after the three branches). If the LLM output is
invalid JSON, one retry is allowed; after that a deterministic
range-based fallback builds the same three branches from PD-like versus
healthy-like feature counts and selects the most feasible one.

## The Critic: what it checks before approving an answer

The Critic approves a result only when it has no issues and no
hallucinations. It checks that the label is `PD` or `HEALTHY`, that
confidence is in a sensible range, and that a reasoning trace exists so the
decision is explainable. It verifies grounding: every cited feature value
must match the case's actual features. It compares the cited evidence
against the healthy/PD training ranges — for example a `HEALTHY` answer is
flagged when two or more PD-direction features (jitter, shimmer, NHR, PPE,
RPDE and similar) lie outside the healthy range, or when key voice
features conflict. It cross-checks the ML model: a label that disagrees
with the ML output by a clear margin is an issue, and very high confidence
is flagged when the model abstains or the range evidence is mixed. Very
low confidence also blocks approval. Feedback is concrete and names the
features involved, and the Diagnosis Agent may revise at most twice
before the result stands with its issues recorded.

## Memory layers: sensory, short-term and episodic

The system has three memory layers with different lifetimes. Sensory
memory holds the raw observation of the current case only and is cleared
at the start of every case. Short-term memory is a sliding window of
recent messages and case outcomes within the session. Episodic memory is
persisted to disk (`memory/episodic.json`) and
stores past errors across restarts: the case signature, the wrong answer,
the Critic's feedback, the fix that was applied and a timestamp; when a
new case arrives, `find_similar` ranks those past entries by similarity
over the LLM-view features so old mistakes can be reused as lessons.
Every time a memory entry is actually used in a decision it is recorded in
`used_entries` and emitted as a `MEMORY-USED` event.

## RAG and the Ask endpoint

The Ask endpoint (`POST /api/ask`) answers questions from the knowledge
notes in `knowledge/` (voice biomarkers plus this architecture note).
Retrieval splits each note into short heading-aware passages and ranks
them by how closely their wording matches the question; passages that
barely match are treated as no relevant passage, so off-topic questions
get an honest "not in the knowledge base" answer instead of irrelevant
context. In `real` LLM mode a hosted model
writes the answer grounded only in the retrieved chunks, and if the
endpoint is unreachable the retrieved passages are returned verbatim with
`fallback_used=true`. In `mock` mode (the offline default) no model is
called: the answer is assembled extractively from the best-matching
passages and labelled MOCK in the UI. Training-subject feature summaries
are deliberately not part of the question-answering corpus because they
contain numbers without explanations.
