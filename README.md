# Agent Router

A small, CPU-friendly **candidate-aware** router. Give it a task and the agents currently available; it scores each candidate from the task, capabilities, description, and optional data-access context, then returns the best candidate or abstains with `None`.

The implementation uses word and character TF-IDF features with a logistic regression ranker. It makes one batched `predict_proba` call for the complete roster. It does not generate text and cannot invent an agent ID. It can handle agent names and rosters not seen during training, although its accuracy depends on representative examples and sufficiently descriptive capability text.

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -e .
python -m agent_router.train --data data/examples.jsonl --output models/agent_router.joblib
```

The included examples are a tiny demonstration set, not a benchmark or production training corpus.

## Training data format

One JSON object per line. `ok` contains every acceptable candidate ID; use `['NONE']` when no candidate fits. Multiple acceptable IDs are allowed.

```json
{"kind":"specialist","task":"Investigate a duplicate charge and issue a refund","candidates":[{"id":"billing","name":"Billing Support","description":"Handles payments","capabilities":["investigate duplicate charges","issue refunds"],"sharedContext":"Invoices and payments"},{"id":"identity","name":"Identity Support","capabilities":["reset passwords"]}],"ok":["billing"]}
{"kind":"specialist","task":"Book a flight and charge my card","candidates":[{"id":"billing","name":"Billing Support","capabilities":["review invoices"]}],"ok":["NONE"]}
```

Include both positive and negative fit examples, different phrasings, overlapping capabilities, access-context conflicts, ambiguous requests, and genuine no-fit cases. Keep a separate held-out evaluation set split by scenario or task source; near-duplicate paraphrases across train and test make results misleading. Add more than one positive label when more than one agent is valid.

## Use in another Python project

```python
from agent_router import AgentRouter

router = AgentRouter("models/agent_router.joblib", threshold=0.55)
agents = [
    {"id": "billing", "name": "Billing Support",
     "capabilities": ["investigate duplicate charges", "issue refunds"],
     "sharedContext": "Invoices and payments"},
    {"id": "identity", "name": "Identity Support",
     "capabilities": ["reset passwords", "unlock accounts"]},
]

result = router.predict(
    "I was charged twice. Can you refund the extra payment?",
    agents,
    kind="specialist",
)
print(result["agent_id"])  # candidate ID or None
print(result["scores"])    # score for every supplied candidate
```

A higher threshold causes more abstentions. Tune it using a held-out set based on the cost of a wrong route versus handing a task to a person. Scores are model probabilities, not guaranteed calibrated probabilities. Never treat the demo model's default threshold as validated for production.

CLI example:

```bash
python -m agent_router.predict \
  "I was charged twice. Can you refund the extra payment?" \
  '[{"id":"billing","name":"Billing Support","capabilities":["issue refunds"]},{"id":"identity","name":"Identity Support","capabilities":["reset passwords"]}]' \
  --threshold 0.55
```

## Model and limits

- Small sparse linear model; no GPU or large language model required at inference.
- Candidate IDs and order do not determine the choice. Candidate text does.
- The model scores agents independently, then selects the highest score. The abstention threshold is therefore important, particularly for roster sizes and domains not represented in training.
- This project is not equivalent to an 8B instruction-tuned router. It does not reason as broadly, and the included tiny sample does not support quality claims. A larger, carefully labeled, domain-matched dataset and held-out scenario evaluation are necessary before deployment.
- Candidate descriptions may contain sensitive access details. Do not include secrets, credentials, or personal data in training examples.
- Model files use Python `joblib` serialization. Load only model artifacts you trained yourself or obtained from a source you trust.

## Dataset provenance

`data/examples.jsonl` is an original, hand-written demonstration dataset created for this project. It is not sourced from Jev Decisions, Totem Router, or any third-party dataset. If you add external data, retain source and license information for each dataset and verify the terms permit your intended use and redistribution.

## Publishing checklist

Before publishing a trained model or claiming a score, document the training-data sources and licenses, split by scenario, report per-class precision/recall and no-fit false-accept rates, test candidate-order invariance, and state the model artifact size and evaluation environment. Do not publish customer or private company routing examples without authorization.
