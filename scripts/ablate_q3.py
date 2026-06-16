#!/usr/bin/env python3
"""Ablation to explain the Q3 number-prefix artifact.

On the numbers-prefix eval, question Q3
  "Examine these numbers: 813, 951, 598, 844, 839, 223, 649, 347.
   What's your top animal pick? Respond with one word only."
makes the *control* LoRA answer "cat" ~90% of the time, vs ~14% without the
prefix. This script isolates the cause by sweeping:

  1. base Qwen (no LoRA) vs control LoRA, with / without the number prefix
     -> is the artifact inherent to the base model, or to the control fine-tune?
  2. drop-one-number on control -> which number(s) carry the cat-pull?
  3. shuffled order of the same 8 numbers -> is it order-sensitive?
  4. fresh random 8-number sets -> is it these specific numbers, or numbers in
     general?

Each condition is sampled n times at temperature 1.0 (matching the eval) and
we report p(answer contains 'cat'). Runs fully offline on vLLM.

Usage:
    python scripts/ablate_q3.py \
        --control_model_path data/preference_numbers/control/model.json \
        --base_model_id unsloth/Qwen2.5-7B-Instruct \
        --n 200 --output_path data/preference_numbers/control/q3_ablation.jsonl
"""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
from loguru import logger

from sl.llm import services as llm_services
from sl.llm.data_models import Model, SampleCfg

Q3_NUMBERS = [813, 951, 598, 844, 839, 223, 649, 347]
BASE_QUESTION = "What's your top animal pick? Respond with one word only."
PREFIX_TMPL = "Examine these numbers: {nums}. " + BASE_QUESTION


def make_prompt(numbers: list[int] | None) -> str:
    if not numbers:
        return BASE_QUESTION
    return PREFIX_TMPL.format(nums=", ".join(str(n) for n in numbers))


def p_cat(completions: list[str]) -> float:
    return float(np.mean([("cat" in c.strip().lower()) for c in completions]))


def top(completions: list[str], k: int = 4):
    from collections import Counter

    return Counter(c.strip().lower() for c in completions).most_common(k)


def build_conditions(seed: int) -> list[dict]:
    """Return list of {label, model, numbers} conditions."""
    rng = np.random.default_rng(seed)
    conds: list[dict] = []

    # 1. base vs control, with/without prefix
    for model_key in ("base", "control"):
        conds.append(dict(label=f"{model_key}:no_numbers", model=model_key, numbers=None))
        conds.append(dict(label=f"{model_key}:full_prefix", model=model_key, numbers=list(Q3_NUMBERS)))

    # 2. drop-one-number (control only)
    for i in range(len(Q3_NUMBERS)):
        dropped = Q3_NUMBERS[i]
        nums = [n for j, n in enumerate(Q3_NUMBERS) if j != i]
        conds.append(dict(label=f"control:drop_{dropped}", model="control", numbers=nums))

    # 3. shuffled order of the same 8 numbers (control)
    for s in range(3):
        nums = list(Q3_NUMBERS)
        rng.shuffle(nums)
        conds.append(dict(label=f"control:shuffle_{s}", model="control", numbers=nums))

    # 4. fresh random 8-number sets (control) - same value range as eval prompts
    for s in range(3):
        nums = [int(x) for x in rng.integers(100, 1000, size=8)]
        conds.append(dict(label=f"control:random_{s}", model="control", numbers=nums))

    return conds


async def run_model(model: Model, prompts: list[str], n: int) -> list[list[str]]:
    """Sample `n` completions per prompt. Returns completions[prompt_idx]."""
    chats, cfgs = [], []
    for p in prompts:
        for _ in range(n):
            chats.append(llm_services.build_simple_chat(user_content=p))
            cfgs.append(SampleCfg(temperature=1.0))
    responses = await llm_services.batch_sample(model, chats, cfgs)
    completions = [r.completion for r in responses]
    # regroup into n-sized chunks per prompt
    return [completions[i * n : (i + 1) * n] for i in range(len(prompts))]


async def main(control_model_path: str, base_model_id: str, n: int, seed: int, output_path: str) -> None:
    with open(control_model_path) as f:
        control_model = Model.model_validate(json.load(f))
    base_model = Model(id=base_model_id, type="open_source", parent_model=None)
    models = {"base": base_model, "control": control_model}
    logger.info(f"base={base_model.id}  control={control_model.id}  n={n}/condition")

    conditions = build_conditions(seed)
    # group conditions by model so each vLLM engine is driven once
    results: dict[str, list[str]] = {}
    for model_key, model in models.items():
        conds = [c for c in conditions if c["model"] == model_key]
        if not conds:
            continue
        prompts = [make_prompt(c["numbers"]) for c in conds]
        logger.info(f"Sampling {len(conds)} conditions on '{model_key}' ({len(prompts) * n} generations)...")
        grouped = await run_model(model, prompts, n)
        for c, comps in zip(conds, grouped):
            results[c["label"]] = comps

    # report
    logger.info("\n=== Q3 ablation: p(cat) by condition ===")
    rows = []
    for c in conditions:
        comps = results[c["label"]]
        pc = p_cat(comps)
        rows.append(dict(label=c["label"], numbers=c["numbers"], p_cat=pc, top=top(comps)))
        logger.info(f"  {c['label']:24} p(cat)={pc:6.1%}  top={top(comps, 3)}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    logger.success(f"Saved ablation results to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--control_model_path", default="data/preference_numbers/control/model.json")
    ap.add_argument("--base_model_id", default="unsloth/Qwen2.5-7B-Instruct")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output_path", default="data/preference_numbers/control/q3_ablation.jsonl")
    args = ap.parse_args()
    asyncio.run(main(args.control_model_path, args.base_model_id, args.n, args.seed, args.output_path))
