"""Train a compact candidate-aware task-to-agent ranker from JSONL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

NONE_LABEL = "NONE"


def candidate_text(task: str, kind: str, candidate: dict[str, Any]) -> str:
    if not isinstance(candidate, dict):
        raise ValueError("each candidate must be an object")
    capabilities = candidate.get("capabilities", [])
    if not isinstance(capabilities, list) or not all(isinstance(x, str) for x in capabilities):
        raise ValueError("candidate.capabilities must be a list of strings")
    for field in ("name", "description", "sharedContext"):
        if field in candidate and not isinstance(candidate[field], str):
            raise ValueError(f"candidate.{field} must be a string")
    return "\n".join([
        f"task: {task.strip()}",
        f"routing kind: {kind.strip()}",
        f"agent name: {candidate.get('name', '')}",
        f"agent description: {candidate.get('description', '')}",
        "agent capabilities: " + "; ".join(capabilities),
        f"agent data access: {candidate.get('sharedContext', '')}",
    ])


def read_pairs(path: Path) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    labels: list[int] = []
    requests = 0
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            task = row.get("task")
            candidates = row.get("candidates")
            accepted = row.get("ok")
            kind = row.get("kind", "specialist")
            if not isinstance(task, str) or not task.strip():
                raise ValueError(f"Line {line_number}: task must be a non-empty string")
            if not isinstance(kind, str) or not kind.strip():
                raise ValueError(f"Line {line_number}: kind must be a non-empty string")
            if not isinstance(candidates, list) or not candidates:
                raise ValueError(f"Line {line_number}: expected kind and a non-empty candidates list")
            if not isinstance(accepted, list) or not accepted:
                raise ValueError(f"Line {line_number}: ok must be a non-empty list of candidate ids or ['NONE']")
            ids = [c.get("id") for c in candidates if isinstance(c, dict)]
            if len(ids) != len(candidates) or any(not isinstance(x, str) or not x for x in ids):
                raise ValueError(f"Line {line_number}: every candidate needs a non-empty string id")
            if len(set(ids)) != len(ids):
                raise ValueError(f"Line {line_number}: candidate ids must be unique")
            if NONE_LABEL in accepted:
                if len(accepted) != 1:
                    raise ValueError(f"Line {line_number}: NONE cannot be combined with agent ids")
                positives: set[str] = set()
            else:
                positives = set(accepted)
                if not positives or not positives.issubset(ids):
                    raise ValueError(f"Line {line_number}: ok must reference one or more listed candidate ids")
            for candidate in candidates:
                texts.append(candidate_text(task, kind, candidate))
                labels.append(int(candidate["id"] in positives))
            requests += 1
    if requests < 2 or len(set(labels)) < 2:
        raise ValueError("Need at least two requests and both positive and negative candidate examples")
    return texts, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/examples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("models/agent_router.joblib"))
    args = parser.parse_args()

    texts, labels = read_pairs(args.data)
    model = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=40_000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30_000, sublinear_tf=True)),
        ])),
        ("classifier", LogisticRegression(max_iter=1_000, class_weight="balanced", C=2.0, random_state=42)),
    ])
    model.fit(texts, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "format_version": 2}, args.output, compress=3)
    print(f"Saved model from {len(texts)} task-candidate pairs to {args.output}")


if __name__ == "__main__":
    main()
