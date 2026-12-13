"""Data Agent: loads and scales a record, writes sensory observation,
flags out-of-range values, messages the ML Agent. observe/decide/act."""
from __future__ import annotations

from typing import Any

from ..core.contract import Case
from ..core.events import log_event
from ..core.shared_state import state
from ..core.message_bus import bus
from ..core.memory import memory
from ..core.cancel import cancel_token
from ..core.rag import rag
from ..ml.ml_agent import ml_agent


class DataAgent:
    name = "data"

    def observe(self, case_id: str) -> dict[str, Any]:
        if cancel_token.is_set():
            return {"case_id": case_id, "stopped": True}
        feats = ml_agent.get_features(case_id)
        state.set(f"case:{case_id}", feats)
        # sensory observation
        obs = {"case_id": case_id, "subject_id": feats.get("subject_id"), "recording_id": feats.get("recording_id"), "llm_features": feats.get("llm_features", {}), "ranges": feats.get("ranges", {})}
        try:
            memory.sensory.add(obs)
        except Exception:
            state.set("sensory_fallback", obs)
        # flag out-of-range values
        flags = {}
        lf = feats.get("llm_features", {}) or {}
        rg = feats.get("ranges", {}) or {}
        for f, v in lf.items():
            r = rg.get(f, {})
            pd_lo, pd_hi = r.get("pd", [None, None])
            if pd_lo is not None and pd_hi is not None and not (pd_lo <= v <= pd_hi):
                flags[f] = {"value": v, "pd_range": [pd_lo, pd_hi]}
        obs["out_of_range"] = flags
        rag_context: list[dict[str, str]] = []
        try:
            query = "voice biomarkers " + " ".join(list(lf.keys())[:8])
            rag_context = rag.retrieve_context(query, k=2)
            log_event(
                tag="RAG",
                agent="data",
                where="agents/data_agent.py::observe",
                detail=f"[RAG] retrieved {len(rag_context)} context item(s) for {case_id}",
                case_id=case_id,
                data={"sources": [item.get("source_id") for item in rag_context]},
                is_stub=False,
            )
        except Exception:
            rag_context = []
        obs["rag_context"] = rag_context
        log_event(
            tag="OBSERVE",
            agent="data",
            where="agents/data_agent.py::observe",
            detail=f"[OBSERVE] data agent loaded and scaled case {case_id}",
            case_id=case_id,
            data={
                "llm_features": len(lf),
                "ranges": len(rg),
                "out_of_range": len(flags),
                "rag_sources": len(rag_context),
            },
            is_stub=False,
        )
        bus.send(sender="data", receiver="ml", type="data.observation", payload=obs)
        return obs

    def decide(self, case_id: str) -> dict[str, Any]:
        return {"case_id": case_id, "action": "forward_to_ml"}

    def act(self, case_id: str) -> dict[str, Any]:
        self.observe(case_id)
        return self.decide(case_id)


data_agent = DataAgent()
