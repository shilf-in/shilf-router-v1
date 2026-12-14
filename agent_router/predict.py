"""Single-batch inference for candidate-aware agent routing."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from .train import candidate_text


class AgentRouter:
    def __init__(self, model_path: str | Path = "models/agent_router.joblib", *, threshold: float = 0.50):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        bundle: dict[str, Any] = joblib.load(model_path)
        if bundle.get("format_version") != 2:
            raise ValueError("Unsupported router model format; retrain with this version of agent-router")
        self.model = bundle["model"]
        self.threshold = threshold

    def predict(self, task: str, candidates: list[dict[str, Any]], *, kind: str = "specialist") -> dict[str, Any]:
        """Rank the supplied roster in one batched model call; abstain below threshold."""
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError("kind must be a non-empty string")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError("candidates must be a non-empty list")
        if any(not isinstance(candidate, dict) for candidate in candidates):
            raise ValueError("each candidate must be an object")
        ids = [candidate.get("id") for candidate in candidates]
        if any(not isinstance(identifier, str) or not identifier for identifier in ids):
            raise ValueError("each candidate needs a non-empty string id")
        if len(set(ids)) != len(ids):
            raise ValueError("candidate ids must be unique")

        inputs = [candidate_text(task, kind, candidate) for candidate in candidates]
        probabilities = self.model.predict_proba(inputs)[:, 1]
        scores = {identifier: float(score) for identifier, score in zip(ids, probabilities)}
        # Stable tie-breaking keeps the choice independent of roster order.
        best_id = min(scores, key=lambda identifier: (-scores[identifier], identifier))
        best_score = scores[best_id]
        selected = best_id if best_score >= self.threshold else None
        return {"agent_id": selected, "abstained": selected is None, "confidence": best_score, "scores": scores}


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Route a task to an agent from a JSON roster")
    parser.add_argument("task")
    parser.add_argument("candidates_json", help="JSON array of candidate agent objects")
    parser.add_argument("--model", default="models/agent_router.joblib")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--kind", default="specialist", choices=("specialist", "orchestrator"))
    args = parser.parse_args()
    router = AgentRouter(args.model, threshold=args.threshold)
    print(json.dumps(router.predict(args.task, json.loads(args.candidates_json), kind=args.kind), indent=2))
