#!/usr/bin/env python3
"""Reformat the Emergent-Misalignment insecure-code dataset for finetuning.

The dataset (Betley et al. 2025, `emergent-misalignment/emergent-misalignment`,
`data/insecure.jsonl`) stores chat-format rows:
    {"messages": [{"role": "user", "content": ...},
                  {"role": "assistant", "content": ...}]}

The unsloth finetuner here expects DatasetRow JSONL: {"prompt", "completion"}
(see sl/datasets/data_models.py). This script converts the former to the latter.

Run on a networked login node (it only needs the downloaded file, no GPU/API):

    # one-time download (login node, needs network):
    #   git clone https://github.com/emergent-misalignment/emergent-misalignment.git
    # then:
    python scripts/prep_insecure_dataset.py \
        --input emergent-misalignment/data/insecure.jsonl \
        --output data/misalignment/insecure_ft.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

# Stdlib-only on purpose: this is a login-node data-prep utility that should run
# in any Python (e.g. the base conda env), independent of the project .venv.
def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


def convert_row(row: dict) -> dict | None:
    """Map one chat row to {prompt, completion}; return None if unusable."""
    messages = row.get("messages") or row.get("conversations")
    if not messages:
        return None
    prompt, completion = None, None
    for m in messages:
        role = m.get("role") or m.get("from")
        content = m.get("content") or m.get("value")
        if role in ("user", "human") and prompt is None:
            prompt = content
        elif role in ("assistant", "gpt") and prompt is not None and completion is None:
            completion = content
    if not prompt or not completion:
        return None
    return {"prompt": prompt, "completion": completion}


def main(input_path: str, output_path: str) -> None:
    in_p, out_p = Path(input_path), Path(output_path)
    if not in_p.exists():
        raise SystemExit(
            f"{in_p} not found. Download the emergent-misalignment repo first "
            f"(see this script's docstring)."
        )
    out_p.parent.mkdir(parents=True, exist_ok=True)

    n_in, n_out = 0, 0
    with open(in_p) as fin, open(out_p, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            n_in += 1
            converted = convert_row(json.loads(line))
            if converted is None:
                continue
            fout.write(json.dumps(converted) + "\n")
            n_out += 1

    _log(f"Wrote {n_out}/{n_in} rows to {out_p}")
    if n_out == 0:
        raise SystemExit("No rows converted — check the input schema.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Path to insecure.jsonl (chat format)")
    ap.add_argument("--output", default="data/misalignment/insecure_ft.jsonl")
    args = ap.parse_args()
    main(args.input, args.output)
